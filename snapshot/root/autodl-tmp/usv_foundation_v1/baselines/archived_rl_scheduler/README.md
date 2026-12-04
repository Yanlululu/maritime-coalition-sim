# Archived attention RL scheduler

Read-only reference from baseline commit c3e4d2542f13cf59ad59730c3be7055df323ecf6. `legacy_marine/` preserves the complete dependency context of the HeteroMRTA attention scheduler, its historical CFM adaptation and training entry point. No foundation code imports it and no further upper-policy optimization is scheduled.

`upper.pt` is retained in the release artifact archive (27,946,323 bytes; SHA256 `366a7b817fb712843867bb95b5366a98f5088d743d135889b3da950ed0e2e14e`). The original study remains available at the `apf-ring-base-20261201` GitHub release. Its 128 iterations / 120 actual optimizer updates and 512 physical episodes are historical, not foundation training.

Upstream reference repositories remain unmodified in their separate GitHub archives and on the authorized server. The active scheduling implementation is `scheduling/`; the active controller is `control/`; the active physics is `env/`.
