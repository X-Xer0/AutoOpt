"""RQ client - enqueue jobs from the API"""

import os


def enqueue_job(job_id: str) -> bool:
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

    try:
        import redis
        from rq import Queue
        conn = redis.from_url(redis_url)
        q = Queue("default", connection=conn)
        q.enqueue(
            "autoopt_worker.orchestrator.execute_job",
            args=(job_id, os.environ.get("DATABASE_URL", "sqlite:///./autoopt_dev.db")),
            job_timeout="2h",
            job_id=f"job-{job_id}",
        )
        return True
    except Exception as e:
        print(f"Could not enqueue job: {e}")
        return False
