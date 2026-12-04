# AutoDL research source preservation — 2026-12-04

This independent preservation branch saves the AutoDL usv source and provenance snapshot. It does not replace the repository's working main branch or assert a new research release.

* `snapshot/root/...` and `snapshot/tmp/...` contain original source, configuration, documentation, and selected supporting assets under their original absolute path components.
* `embedded/...members/` contains source and configuration extracted from historical source/deployment archives. Original archive paths, hashes, member paths and modes are recorded in metadata. Tar hardlink payloads are stored as ordinary Git blobs, with original link information in the archive manifest.
* `metadata/source-manifest-*.jsonl` maps every captured file to its Git path, SHA-256, original mode and source location. 40,202 file entries are present in this repository group.
* `metadata/symlink-manifest-*.jsonl` retains link text and original paths. Links are recorded rather than materialized here: they may reference environments, research weights or absolute paths outside the source snapshot. A link record is not a claim that its binary target is backed up in Git.
* Environment package names/versions and Conda build metadata are included. Virtual environments, compiler caches, Git internals, private credentials, large training weights and replay data are excluded from the source snapshot. JSON and CSV research configuration/provenance are deliberately retained broadly; this includes generated ROS launch parameters and research result metadata.

Preserve case-sensitive paths. In particular, upstream ARBoids contains both `Utils` and `utils`. Restore or inspect a working tree on a case-sensitive filesystem; this snapshot was imported directly into bare Git without Windows extraction or newline conversion. Filename characters that Windows Git cannot represent (including literal backslashes and control characters) are percent-encoded in Git paths; the manifest retains the exact original path and is authoritative for restoration.

For restore, use the source manifest and place `snapshot/` contents beneath a chosen filesystem root, preserving paths and executable modes. Review the symlink manifest and source dependency locations before reconstructing links. Archived binary outcomes are handled separately after remote verification of this source commit.

The snapshot was read while other tasks remained resident. Capture metadata records timestamps and any files that changed during a read. Source was not edited on the server. Source and archive hashes describe captured bytes, not scientific correctness or completion of the represented experiments.
