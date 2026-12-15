from ..models.model import CandidateStatus, JobStatus

JOB_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.CREATED: {JobStatus.VALIDATING},
    JobStatus.VALIDATING: {JobStatus.DOWNLOADING, JobStatus.FAILED},
    JobStatus.DOWNLOADING: {JobStatus.PROFILING, JobStatus.FAILED},
    JobStatus.PROFILING: {JobStatus.BASELINE_BENCHMARKING, JobStatus.FAILED},
    JobStatus.BASELINE_BENCHMARKING: {JobStatus.PLANNING, JobStatus.FAILED},
    JobStatus.PLANNING: {JobStatus.QUEUED, JobStatus.FAILED},
    JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLING},
    JobStatus.RUNNING: {JobStatus.EVALUATING, JobStatus.EXPORTING, JobStatus.COMPLETED, JobStatus.PARTIALLY_COMPLETED, JobStatus.FAILED, JobStatus.CANCELLING},  # noqa: E501
    JobStatus.EVALUATING: {JobStatus.EXPORTING, JobStatus.PARTIALLY_COMPLETED, JobStatus.FAILED, JobStatus.CANCELLING},  # noqa: E501
    JobStatus.EXPORTING: {JobStatus.COMPLETED, JobStatus.PARTIALLY_COMPLETED, JobStatus.FAILED, JobStatus.CANCELLING},  # noqa: E501
    JobStatus.COMPLETED: set(),
    JobStatus.CANCELLING: {JobStatus.CANCELLED, JobStatus.PARTIALLY_COMPLETED},
    JobStatus.CANCELLED: set(),
    JobStatus.FAILED: set(),
    JobStatus.PARTIALLY_COMPLETED: set(),
}

CANDIDATE_TRANSITIONS: dict[CandidateStatus, set[CandidateStatus]] = {
    CandidateStatus.QUEUED: {CandidateStatus.RUNNING, CandidateStatus.FAILED, CandidateStatus.CANCELLED},  # noqa: E501
    CandidateStatus.RUNNING: {CandidateStatus.EVALUATING, CandidateStatus.EXPORTING, CandidateStatus.COMPLETED, CandidateStatus.FAILED, CandidateStatus.CANCELLED},  # noqa: E501
    CandidateStatus.EVALUATING: {CandidateStatus.EXPORTING, CandidateStatus.FAILED_CONSTRAINT, CandidateStatus.FAILED, CandidateStatus.CANCELLED},  # noqa: E501
    CandidateStatus.EXPORTING: {CandidateStatus.COMPLETED, CandidateStatus.FAILED, CandidateStatus.CANCELLED},  # noqa: E501
    CandidateStatus.COMPLETED: set(),
    CandidateStatus.FAILED_CONSTRAINT: set(),
    CandidateStatus.FAILED: set(),
    CandidateStatus.CANCELLED: set(),
}


def transition_job(current: JobStatus, target: JobStatus) -> JobStatus:
    allowed = JOB_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise ValueError(
            f"Illegal job state transition: {current.value} -> {target.value}"
        )
    return target


def transition_candidate(current: CandidateStatus, target: CandidateStatus) -> CandidateStatus:
    allowed = CANDIDATE_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise ValueError(
            f"Illegal candidate state transition: {current.value} -> {target.value}"
        )
    return target
