"""Initialize the Datastore user records used by the API.

- 1 admin, 2 instructors, 6 students, each with a placeholder Auth0 sub.
- Adds nothing if the users kind already has any entity -> safe to rerun.

    python -m scripts.seed_users
"""

from google.cloud import datastore


client = datastore.Client()

# required role layout for the starter users
roles = ["admin"] + ["instructor"] * 2 + ["student"] * 6

# stop if users already exist
existing = list(client.query(kind="users").fetch())

if existing:
    print(f"'users' already has {len(existing)} entities. Not adding more.")
else:
    for role in roles:
        entity = datastore.Entity(key=client.key("users"))
        entity.update({"role": role, "sub": "placeholder"})
        client.put(entity)

        print(f"created {role} id={entity.key.id}")

    print("done: 9 users created")
