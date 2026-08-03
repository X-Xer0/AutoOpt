"""RQ task definitions"""


def run_job_orchestrator(job_id: str, db_url: str, artifact_store_path: str):
    import sqlmodel
    from autoopt_worker.orchestrator import execute_candidate

    from autoopt_api.models.model import CandidateRun, OptimizationJob
    engine = sqlmodel.create_engine(db_url)

    with sqlmodel.Session(engine) as session:
        job = session.get(OptimizationJob, job_id)
        if not job:
            return {"status": "error", "reason": "Job not found"}

        candidates = session.exec(
            sqlmodel.select(CandidateRun).where(CandidateRun.job_id == job_id)
        ).all()

        results = []
        for candidate in candidates:
            result = execute_candidate(
                candidate.id,
                job_id,
                candidate.pipeline_spec,
                db_url,
                artifact_store_path,
            )
            results.append(result)

        return {"status": "completed", "results": results}
