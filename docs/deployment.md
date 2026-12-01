# Deployment (Google App Engine)

`app.yaml` configures the App Engine standard environment with Python 3.12,
an F1 instance class and a maximum of one instance. Configure a billing
account and budget alert before provisioning resources. The instance cap
and budget alerts do not guarantee zero charges.

The extended API is not currently deployed. The following procedure describes
its deployment configuration.

[README](../README.md) · [Architecture](architecture.md) · [OpenAPI contract](openapi.yaml)

## Provision and deploy

1. Install the gcloud CLI, then run `gcloud auth login` and
   `gcloud config set project YOUR_PROJECT_ID`.
2. In the Google Cloud console, create the App Engine app, Firestore in
   **Datastore mode**, and a Cloud Storage bucket for avatars (choose a region appropriate for the deployment; check current pricing).
3. In Auth0, create a Regular Web Application with the Resource Owner Password
   grant enabled (used by `POST /users/login`).
4. Copy `secret_env.example.yaml` to `secret_env.yaml` and fill it in. The file
   is gitignored, and `app.yaml` includes it at deploy time, to keep credentials outside version control. Verify that the file is
   ignored before committing.
5. Seed the starter users once: `gcloud auth application-default login`, then
   `python -m scripts.seed_users`. Create matching users in Auth0 and set each
   one's `sub` on its Datastore entity.
6. Run `gcloud app deploy`, then use `gcloud app browse` to open the deployed
   service. Verify the API with an authenticated request appropriate to the
   caller's role.

## Deployment boundaries

`.gcloudignore` keeps tests, evals, docs and local files out of the upload.
The AI features read `ANTHROPIC_API_KEY` from `secret_env.yaml`; without it,
the planner still works from explicit settings with template explanations.
