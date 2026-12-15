"""RQ client - enqueue jobs from the API.

The worker reads DATABASE_URL from its own environment; credentials are
never serialized into Redis as job arguments.
"""

import logging
import os

log = logging.getLogger(__name__)


def enqueue_job(job_id: str) -> bool:
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

    try:
        import redis
        from rq import Queue
        from rq.exceptions import DuplicateJobError

        conn = redis.from_url(redis_url)
        q = Queue("default", connection=conn)
        try:
            q.enqueue(
                "autoopt_worker.orchestrator.execute_job_wrapper",
                args=(job_id,),
                job_timeout="2h",
                job_id=f"job-{job_id}",
            )
        except DuplicateJobError:
            log.info("Job %s already enqueued; skipping duplicate", job_id)
            return True
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("Could not enqueue job %s: %s", job_id, e)
        return False
