// Copyright (c) Aptos Foundation
// Licensed pursuant to the Innovation-Enabling Source Code License, available at https://github.com/aptos-labs/aptos-core/blob/main/LICENSE

//! Drives `JellyfishMerkleTree` batch commits against
//! `position_merkle_db`. Given a set of `MerkleLeafUpdate`s (per-write
//! state_key_hash + state_key + value_hash) at a target version,
//! produces the new `position_root` hash and writes the associated
//! `TreeUpdateBatch` into `position_merkle_db`'s JMT column families.
//!
//! This is the missing bridge between `PositionCommitter` (which
//! collects updates into an `Vec<MerkleLeafUpdate>`) and the
//! on-disk position JMT. Callers invoke `apply_batch` right after
//! `PositionCommitter::apply` in the same commit scope.

#![forbid(unsafe_code)]

use crate::{
    native_state_committer::MerkleLeafUpdate,
    position_db::NUM_NATIVE_VALUE_SHARDS,
    position_merkle_db::PositionMerkleDb,
    schema::{
        jellyfish_merkle_node::JellyfishMerkleNodeSchema, stale_node_index::StaleNodeIndexSchema,
        stale_node_index_cross_epoch::StaleNodeIndexCrossEpochSchema,
    },
};
use aptos_crypto::{hash::SPARSE_MERKLE_PLACEHOLDER_HASH, HashValue};
use aptos_jellyfish_merkle::{JellyfishMerkleTree, StaleNodeIndex, TreeUpdateBatch};
use aptos_schemadb::batch::SchemaBatch;
use aptos_storage_interface::{AptosDbError, Result};
use aptos_types::{state_store::state_key::StateKey, transaction::Version};
use std::sync::Arc;

pub struct PositionMerkleCommitter {
    merkle_db: Arc<PositionMerkleDb>,
}

impl PositionMerkleCommitter {
    pub fn new(merkle_db: Arc<PositionMerkleDb>) -> Self {
        Self { merkle_db }
    }

    /// Apply a batch of `MerkleLeafUpdate`s at `version`. Returns the
    /// new position subtree root.
    ///
    /// Builds the JMT `value_set` from the updates, runs the 16-shard
    /// put pipeline (`batch_put_value_set_for_shard` × 16 +
    /// `put_top_levels_nodes`), and writes the aggregated
    /// `TreeUpdateBatch` (new nodes + stale-node index rows) in a
    /// single RocksDB write batch.
    ///
    /// `previous_epoch_ending_version` is the version at which the
    /// preceding epoch ended (looked up by the caller from ledger
    /// metadata). It controls how stale-node-index rows are split
    /// between the regular `StaleNodeIndexSchema` CF (intra-epoch
    /// turnover — fair game for the merkle pruner) and the
    /// `StaleNodeIndexCrossEpochSchema` CF (nodes whose
    /// creation-version sits in a prior epoch — must be kept around
    /// for that epoch's snapshot to remain reconstructable). Pass
    /// `None` before any epoch has ended (e.g. genesis) and on tests
    /// that don't care about epoch-snapshot pruning. Matches
    /// `state_merkle_db::write_merkle_tree_update_batch_to_shard`.
    ///
    /// When `updates` is empty (a block with no Position writes), the
    /// position subtree is unchanged: the root is whatever was
    /// committed at the most recent prior version. Returning the
    /// empty-tree placeholder here would silently disagree with that
    /// prior root and break composite-root verification at this
    /// version, so we look up the previous root explicitly.
    pub fn apply_batch(
        &self,
        version: Version,
        previous_epoch_ending_version: Option<Version>,
        updates: &[MerkleLeafUpdate],
    ) -> Result<HashValue> {
        if updates.is_empty() {
            // No prior version exists at version 0 → empty tree.
            return match version.checked_sub(1) {
                Some(prev) => self.merkle_db.get_root_hash(prev),
                None => Ok(*SPARSE_MERKLE_PLACEHOLDER_HASH),
            };
        }

        // Build the value set: HashValue -> Option<&(HashValue, StateKey)>
        // where None encodes a tombstone leaf. The JMT api is strict
        // about reference lifetimes; own the StateKey + hash tuples.
        let mut leaf_store: Vec<(HashValue, Option<(HashValue, StateKey)>)> =
            Vec::with_capacity(updates.len());
        for u in updates {
            match u.value_hash {
                Some(v) => leaf_store.push((u.state_key_hash, Some((v, u.state_key.clone())))),
                None => leaf_store.push((u.state_key_hash, None)),
            }
        }
        // Re-borrow for the put_value_set API signature.
        let value_set_refs: Vec<(HashValue, Option<&(HashValue, StateKey)>)> =
            leaf_store.iter().map(|(h, v)| (*h, v.as_ref())).collect();

        let tree = JellyfishMerkleTree::new(self.merkle_db.as_ref());
        let mut tree_update_batch = TreeUpdateBatch::new();
        let mut shard_root_nodes = Vec::with_capacity(NUM_NATIVE_VALUE_SHARDS);

        for shard_id in 0..NUM_NATIVE_VALUE_SHARDS as u8 {
            let shard_value_set: Vec<_> = value_set_refs
                .iter()
                .filter(|(k, _)| k.nibble(0) == shard_id)
                .cloned()
                .collect();
            let (shard_root_node, shard_batch) = tree
                .batch_put_value_set_for_shard(
                    shard_id,
                    shard_value_set,
                    None,
                    version.checked_sub(1),
                    version,
                )
                .map_err(|e| {
                    AptosDbError::Other(format!(
                        "position JMT batch_put_value_set_for_shard({shard_id}) failed: {e}"
                    ))
                })?;
            tree_update_batch.combine(shard_batch);
            shard_root_nodes.push(shard_root_node);
        }

        let (root_hash, _leaf_count, top_levels_batch) = tree
            .put_top_levels_nodes(shard_root_nodes, version.checked_sub(1), version)
            .map_err(|e| {
                AptosDbError::Other(format!("position JMT put_top_levels_nodes failed: {e}"))
            })?;
        tree_update_batch.combine(top_levels_batch);

        // Commit the TreeUpdateBatch to position_merkle_db.
        self.commit_tree_batch(tree_update_batch, previous_epoch_ending_version)?;
        Ok(root_hash)
    }

    fn commit_tree_batch(
        &self,
        batch: TreeUpdateBatch<StateKey>,
        previous_epoch_ending_version: Option<Version>,
    ) -> Result<()> {
        let mut write = SchemaBatch::new();
        for (node_key, node) in batch.node_batch.iter().flatten() {
            write
                .put::<JellyfishMerkleNodeSchema>(node_key, node)
                .map_err(|e| AptosDbError::Other(format!("JMT node put failed: {e}")))?;
        }
        for stale in batch.stale_node_index_batch.iter().flatten() {
            let row = StaleNodeIndex {
                stale_since_version: stale.stale_since_version,
                node_key: stale.node_key.clone(),
            };
            // Stale entries whose node was created at or before the
            // previous epoch boundary go to the cross-epoch CF — the
            // epoch-snapshot keeper needs them to remain queryable
            // independent of the regular pruner. Mirrors
            // `state_merkle_db::write_merkle_tree_update_batch_to_shard`.
            if previous_epoch_ending_version
                .is_some_and(|prev| row.node_key.version() <= prev)
            {
                write
                    .put::<StaleNodeIndexCrossEpochSchema>(&row, &())
                    .map_err(|e| {
                        AptosDbError::Other(format!("JMT cross-epoch stale index put failed: {e}"))
                    })?;
            } else {
                write
                    .put::<StaleNodeIndexSchema>(&row, &())
                    .map_err(|e| AptosDbError::Other(format!("JMT stale index put failed: {e}")))?;
            }
        }
        self.merkle_db
            .inner()
            .write_schemas(write)
            .map_err(|e| AptosDbError::Other(format!("position_merkle_db commit failed: {e}")))?;
        Ok(())
    }
}
