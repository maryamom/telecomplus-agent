# Deployment — Cloud Run, Neon, Upstash

The service runs as one container (`Dockerfile`): the FastAPI API on `$PORT` and the Data MCP server
on `127.0.0.1:8001` inside it (`docker/start.sh`). The Streamlit demo is a second Cloud Run service
built from the same image. Postgres + pgvector is hosted on Neon, Redis on Upstash (free tiers).

`.github/workflows/cd.yml` deploys on every push to `main` once the secrets below exist; until then
the deploy job is skipped. Claude Code prepared these files; **the author creates the cloud
accounts, the secrets, and pushes `main`** (nothing here is run by an agent).

## Security before anything is public

- `API_REQUIRE_TOKEN=true` is set by the CD workflow: every `/chat` and `/confirm` call needs
  `Authorization: Bearer <token>`. The token is looked up in `MCP_TOKENS` and must belong to the
  `customer_id` of the request (401 without a valid token, 403 for another customer).
- Tokens are random strings you generate; they are the only thing that maps a caller to a
  customer. Never reuse them elsewhere, rotate them by changing the `MCP_TOKENS` secret.
- The data is fictional (course tables). The UI shows a banner saying so and that the assistant
  is an AI.

## One-time setup (≈ 30 min)

### 1. Postgres on Neon (free)

1. Create a project at https://neon.tech (region close to your Cloud Run region), copy the
   connection string of the owner role: `postgresql://<owner>:<pw>@<host>/<db>?sslmode=require`.
2. In the Neon SQL editor: `CREATE EXTENSION IF NOT EXISTS vector;`
3. From your machine, with the course data in `data/raw/`, load the tables, the read-only role and
   the FAQ index into Neon (the loader creates `agent_ro` with the password you put in the URL):

   ```bash
   DATABASE_URL='postgresql://<owner>:<pw>@<host>/<db>?sslmode=require' \
   DATABASE_URL_RO='postgresql://agent_ro:<choose-a-password>@<host>/<db>?sslmode=require' \
   make load-data
   ```

   The FAQ index uses the embedding model of your `.env` (`MODEL_EMBEDDING`); keep the same one in
   Cloud Run, or the vectors will not match.

### 2. Redis on Upstash (free)

Create a Redis database at https://upstash.com and copy its URL: `rediss://default:<pw>@<host>:6379`.
It holds the write-action rate limit (3 requests per thread per hour).

### 3. Google Cloud

```bash
PROJECT=<your-project-id>          # create it in the console first, with billing enabled
REGION=europe-west1
gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create telecomplus --repository-format=docker --location="$REGION"

# Service account used by GitHub Actions, with only the roles the deployment needs
gcloud services enable iamcredentials.googleapis.com sts.googleapis.com
gcloud iam service-accounts create github-deployer
SA="github-deployer@$PROJECT.iam.gserviceaccount.com"
for role in roles/run.admin roles/artifactregistry.writer roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role="$role"
done

# Keyless authentication (Workload Identity Federation): GitHub's OIDC token is exchanged for
# short-lived credentials, and only this repository may impersonate the service account.
# No JSON key exists, so none can leak (new organisations also block key creation by default).
gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github-repo --location=global \
  --workload-identity-pool=github --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository \
  --attribute-condition="assertion.repository=='<owner>/<repo>'"
PN=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
gcloud iam service-accounts add-iam-policy-binding "$SA" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PN/locations/global/workloadIdentityPools/github/attribute.repository/<owner>/<repo>"
echo "GCP_WIF_PROVIDER=projects/$PN/locations/global/workloadIdentityPools/github/providers/github-repo"

# Keep only the 2 newest images (storage beyond 0.5 GB is billed)
echo '[{"name":"keep-2","action":{"type":"Keep"},"mostRecentVersions":{"keepCount":2}},{"name":"delete-rest","action":{"type":"Delete"},"condition":{"tagState":"ANY"}}]' > policy.json
gcloud artifacts repositories set-cleanup-policies telecomplus --location="$REGION" --policy=policy.json --no-dry-run
```

Cloud Run's free tier covers this demo when it scales to zero (`--min-instances=0`); the first
request after a pause takes a few seconds (cold start). Set a budget alert in the console.

### 4. GitHub secrets (Settings → Secrets and variables → Actions)

| Secret | Value |
|---|---|
| `GCP_PROJECT_ID` | your project id — **its presence switches the deployment on** |
| `GCP_REGION` | e.g. `europe-west1` (same as the Artifact Registry repository) |
| `GCP_WIF_PROVIDER` | `projects/<number>/locations/global/workloadIdentityPools/github/providers/github-repo` |
| `GCP_SERVICE_ACCOUNT` | `github-deployer@<project>.iam.gserviceaccount.com` |
| `DATABASE_URL` | Neon owner URL (the API stores conversation checkpoints with it) |
| `DATABASE_URL_RO` | Neon `agent_ro` URL (all customer data is read through it) |
| `REDIS_URL` | Upstash URL |
| `MCP_TOKENS` | JSON `{"<random-token>": <customer_id>, ...}` — one token per demo customer |
| `OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY` | provider keys used by your models |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse project keys (traces, cost, feedback) |
| `SMOKE_TOKEN`, `SMOKE_CUSTOMER_ID` | one token of `MCP_TOKENS` and its customer id, for the post-deploy question |
| `DEMO_CUSTOMERS` | same JSON as `MCP_TOKENS`, for the Streamlit login; leave unset to skip the UI |

Optional **variables** (not secrets): `MODEL_ROUTER`, `MODEL_SYNTHESIZER`, `MODEL_SQL`,
`MODEL_JUDGE`, `MODEL_REVIEWER`, `MODEL_EMBEDDING`, `LANGFUSE_HOST`. Without them the workflow uses
the models of the measured runs (`openai/gpt-6-luna` for router, synthesizer and SQL).

Generate tokens with: `python -c "import secrets; print(secrets.token_urlsafe(24))"`.

The keys end up as Cloud Run environment variables, visible only to the project's IAM members.
A stricter setup moves them to Secret Manager and uses `secrets:` in `deploy-cloudrun`.

### 5. Deploy

Push `main`. The CD workflow builds the image, pushes it to Artifact Registry, deploys
`telecomplus-api` (and `telecomplus-ui` when `DEMO_CUSTOMERS` is set), then fails unless `/health`
answers, an unauthenticated `/chat` gets 401, and one authenticated question gets an answer.
The URLs are printed in the workflow log and in the Cloud Run console.

## Load test on the deployed API

```bash
make load-test HOST=https://telecomplus-api-<hash>-<region>.a.run.app LOAD_TOKENS='<same JSON as MCP_TOKENS>'
```

20 simulated users (Locust), 10 minutes, at most 200 requests, questions from `testset_v1`. It
overwrites `results/load_test.json` with `host` set to the Cloud Run URL. Commit that file.

## Run the image locally

```bash
docker build -t telecomplus-agent .
docker run --rm -p 8080:8080 --env-file .env -e API_REQUIRE_TOKEN=true \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:5432/telecomplus \
  -e DATABASE_URL_RO=postgresql://agent_ro:agent_ro@host.docker.internal:5432/telecomplus \
  telecomplus-agent
curl localhost:8080/health
```

## Switching a model

Change the `MODEL_<ROLE>` variable (GitHub variable for Cloud Run, `.env` locally). The judge and
the reviewer must stay on a different provider from the synthesizer (`common/llm.py` refuses
otherwise). Re-run the evaluation after any change: the cache key includes every model, so the
results are recomputed.
