# Kubernetes Deployment

This directory contains Kubernetes manifests for deploying the College Canteen Rush Kochi API.

## Files

- `deployment.yaml` - Defines the API Deployment, replicas, container configuration and resource limits.
- `service.yaml` - Exposes the API Deployment internally through a Kubernetes ClusterIP Service.

## Deployment Prerequisites

- Kubernetes cluster
- Docker image built for the API
- Kubernetes CLI (`kubectl`)

## Deployment

Apply the deployment configuration:

```bash
kubectl apply -f deployment.yaml
```

Apply the service configuration:

```bash
kubectl apply -f service.yaml
```

## Verify

Check the deployment:

```bash
kubectl get deployments
```

Check Pods:

```bash
kubectl get pods
```

Check Services:

```bash
kubectl get services
```

## Cleanup

Remove the resources:

```bash
kubectl delete -f service.yaml
kubectl delete -f deployment.yaml
```