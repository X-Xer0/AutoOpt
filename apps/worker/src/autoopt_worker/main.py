"""Worker entrypoint - RQ worker main"""

import os


def main():
    print("Starting AutoOpt Worker...")

    db_url = os.environ.get("DATABASE_URL", "sqlite:///./autoopt_dev.db")
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    artifact_store_path = os.environ.get("ARTIFACT_STORE_PATH", "./artifacts")

    print(f"  DB: {db_url.split('://')[0]}://...")
    print(f"  Redis: {redis_url.split('://')[0]}://...")
    print(f"  Artifacts: {artifact_store_path}")

    try:
        import redis
        from rq import Connection, Queue, Worker

        conn = redis.from_url(redis_url)
        with Connection(conn):
            queues = [Queue("default", connection=conn)]
            worker = Worker(queues)
            worker.work()
    except ImportError as e:
        print(f"ERROR: rq/redis not installed: {e}")
        raise SystemExit(1) from e
    except Exception as e:
        print(f"ERROR connecting to Redis: {type(e).__name__}")
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()
