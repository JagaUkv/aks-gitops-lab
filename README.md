# aks-gitops-lab

GitOps repository for the 4-day AKS + Argo CD + Istio lab.

| Folder        | Owner        | Purpose                                         |
|---------------|--------------|-------------------------------------------------|
| bootstrap/    | you (once)   | `root` app-of-apps, applied with kubectl        |
| argocd/       | Argo CD      | AppProject, ApplicationSet, child Applications  |
| apps/podinfo/ | Argo CD      | Kustomize base + dev/prod overlays              |
| mesh/         | Argo CD      | Istio VirtualService, DestinationRule, mTLS     |
| rollout/      | Argo CD      | Argo Rollouts canary + Prometheus analysis      |
| later/        | you          | Day 3/4 apps: move into argocd/ when ready      |
