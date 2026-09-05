# Security policy

This repository must contain code, non-secret example configuration, and
documentation only. Do not commit AWS access keys, Hugging Face tokens,
Bedrock bearer tokens, SSH keys, presigned URLs, account IDs, live instance
addresses, source data, translated data, model weights, or runtime logs.

Use one of these mechanisms at execution time:

- an EC2/ECS/Batch instance role;
- a named AWS profile stored outside this repository; or
- environment variables injected by the scheduler or a secret manager.

`config/.env.example` documents non-secret settings. Local `.env` files are
ignored. Before every commit, run:

```bash
python3 scripts/check_no_secrets.py --tracked
```

The checker is deliberately conservative: an apparent credential blocks the
commit until it is removed, rotated if real, and replaced with a variable name
or example placeholder.
