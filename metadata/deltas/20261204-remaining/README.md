# Remaining AutoDL source preservation delta

This commit continues the existing preservation branch and keeps its research snapshot and cold-storage receipts. It adds fresh-hashed source/configuration changes, temporary pip source files and ROS launch parameters. Source manifests retain original paths, exact SHA-256, Git paths, object IDs and executable modes. Fresh cleanup proofs cover each selected source path in pip/launch cleanup scopes. No server files or running/paused jobs were modified.

Three incomplete NumPy/SciPy wheel downloads cannot be opened as ZIP archives. Their extraction errors remain recorded; they are classified as third-party download fragments, not research source bundles. Their currently present bytes must be archived and hash-verified before cleanup. This source commit itself does not authorize deletion or claim binary archival completion.
