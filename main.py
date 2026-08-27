import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


app = FastAPI()


# ============================================================
# CONSTANTS
# ============================================================

TIMESTAMP_RE = re.compile(
    r"^"
    r"(\d{4})-(\d{2})-(\d{2})"
    r"T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})"
    r"$"
)

URI_RE = re.compile(r"^gs://[^/]+/[^/]+$")

GENERATION_RE = re.compile(r"^[0-9]+$")

CRC32C_RE = re.compile(r"^[0-9a-f]{8}$")


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc):
    return JSONResponse(
        status_code=400,
        content={"error": "INVALID_INPUT"},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc):
    if exc.status_code == 400:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "INVALID_INPUT"},
    )


# ============================================================
# DETERMINISTIC JSON
# ============================================================

def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def utf8(value):
    return value.encode("utf-8")


def sorted_reason_codes(codes):
    return sorted(set(codes), key=utf8)


# ============================================================
# CRC32C
# ============================================================

CRC32C_POLY = 0x82F63B78


def build_crc32c_table():
    table = []

    for i in range(256):
        crc = i

        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ CRC32C_POLY
            else:
                crc >>= 1

        table.append(crc)

    return table


CRC32C_TABLE = build_crc32c_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF

    for byte in data:
        crc = CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)

    return crc ^ 0xFFFFFFFF


def crc32c_hex(data: bytes) -> str:
    return f"{crc32c(data):08x}"


# ============================================================
# TIMESTAMPS
# ============================================================

def parse_timestamp(value):
    if not isinstance(value, str):
        return None

    match = TIMESTAMP_RE.fullmatch(value)

    if match is None:
        return None

    (
        year,
        month,
        day,
        hour,
        minute,
        second,
        fraction,
        offset,
    ) = match.groups()

    year = int(year)
    month = int(month)
    day = int(day)
    hour = int(hour)
    minute = int(minute)
    second = int(second)

    # Validate timezone offset.
    if offset == "Z":
        offset_minutes = 0
    else:
        sign = 1 if offset[0] == "+" else -1
        offset_hour = int(offset[1:3])
        offset_minute = int(offset[4:6])

        if offset_hour > 14:
            return None

        if offset_minute > 59:
            return None

        # +14:01 and -14:01 etc. are invalid.
        if offset_hour == 14 and offset_minute != 0:
            return None

        offset_minutes = sign * (
            offset_hour * 60 + offset_minute
        )

    if fraction is None:
        milliseconds = 0
    else:
        milliseconds = int(fraction.ljust(3, "0"))

    try:
        tz = timezone.utc

        if offset != "Z":
            tz = timezone(
                timedelta(minutes=offset_minutes)
            )

        dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
            milliseconds * 1000,
            tzinfo=tz,
        )

        return dt.astimezone(timezone.utc)

    except ValueError:
        return None


def canonical_timestamp(value):
    dt = parse_timestamp(value)

    if dt is None:
        return None

    milliseconds = dt.microsecond // 1000

    return (
        dt.strftime("%Y-%m-%dT%H:%M:%S")
        + f".{milliseconds:03d}Z"
    )


# ============================================================
# UNICODE CANONICALIZATION
# ============================================================

def canonical_text(value):
    value = unicodedata.normalize("NFKC", value)
    value = value.lower()

    result = []
    whitespace = False

    for char in value:
        if char.isspace():
            if not whitespace:
                result.append(" ")
                whitespace = True
        else:
            result.append(char)
            whitespace = False

    return "".join(result).strip()


# ============================================================
# CONTAMINATION WORD SET
# ============================================================

def unicode_word_set(text):
    words = []
    current = []

    for char in text.lower():
        category = unicodedata.category(char)

        if category.startswith("L") or category.startswith("N"):
            current.append(char)
        else:
            if current:
                words.append("".join(current))
                current = []

    if current:
        words.append("".join(current))

    return set(words)


def jaccard(a, b):
    if not a and not b:
        return 1.0

    union = a | b

    if not union:
        return 1.0

    return len(a & b) / len(union)


# ============================================================
# ROW VALIDATION
# ============================================================

REQUIRED_ROW_KEYS = {
    "id",
    "entity",
    "eventTime",
    "revision",
    "text",
}


def validate_row_shape(row):
    if not isinstance(row, dict):
        return False

    if set(row.keys()) != REQUIRED_ROW_KEYS:
        return False

    if not isinstance(row["id"], str):
        return False

    if not isinstance(row["entity"], str):
        return False

    if not isinstance(row["eventTime"], str):
        return False

    if not isinstance(row["text"], str):
        return False

    revision = row["revision"]

    if isinstance(revision, bool):
        return False

    if not isinstance(revision, int):
        return False

    if revision < 0:
        return False

    if revision > 9007199254740991:
        return False

    if parse_timestamp(row["eventTime"]) is None:
        return False

    return True


# ============================================================
# OBJECT VALIDATION
# ============================================================

def validate_object(obj):
    reasons = []

    if not isinstance(obj, dict):
        return None, ["SCHEMA_INVALID"]

    uri = obj.get("uri")

    if (
        not isinstance(uri, str)
        or URI_RE.fullmatch(uri) is None
    ):
        reasons.append("URI_INVALID")

    generation = obj.get("generation")
    fetched_generation = obj.get("fetchedGeneration")

    generation_valid = (
        isinstance(generation, str)
        and GENERATION_RE.fullmatch(generation) is not None
    )

    fetched_generation_valid = (
        isinstance(fetched_generation, str)
        and GENERATION_RE.fullmatch(fetched_generation) is not None
    )

    if not generation_valid or not fetched_generation_valid:
        reasons.append("GENERATION_INVALID")

    if (
        isinstance(generation, str)
        and isinstance(fetched_generation, str)
        and generation != fetched_generation
    ):
        reasons.append("GENERATION_MISMATCH")

    crc = obj.get("crc32c")
    crc_valid = (
        isinstance(crc, str)
        and CRC32C_RE.fullmatch(crc) is not None
    )

    if not crc_valid:
        reasons.append("CRC32C_INVALID")

    content = obj.get("content")

    if isinstance(content, str) and crc_valid:
        actual = crc32c_hex(
            content.encode("utf-8")
        )

        if actual != crc:
            reasons.append("CRC32C_MISMATCH")

    if obj.get("schemaId") != "training-v1":
        reasons.append("SCHEMA_INVALID")

    if not isinstance(content, str):
        reasons.append("SCHEMA_INVALID")

    rows = []

    if isinstance(content, str):

        if content.strip() == "":
            reasons.append("SCHEMA_INVALID")

        else:
            for line in content.splitlines():

                if line.strip() == "":
                    continue

                try:
                    parsed = json.loads(line)
                except (json.JSONDecodeError, TypeError, ValueError):
                    reasons.append("JSONL_INVALID")
                    continue

                if not validate_row_shape(parsed):
                    reasons.append("SCHEMA_INVALID")
                    continue

                rows.append(parsed)

            if len(rows) == 0:
                reasons.append("SCHEMA_INVALID")

    return rows, sorted_reason_codes(reasons)


# ============================================================
# CANONICAL ROW
# ============================================================

def canonical_row(row):
    return {
        "id": row["id"],
        "entity": canonical_text(row["entity"]),
        "eventTime": canonical_timestamp(row["eventTime"]),
        "revision": row["revision"],
        "text": canonical_text(row["text"]),
    }


def row_json(row):
    return compact_json({
        "id": row["id"],
        "entity": row["entity"],
        "eventTime": row["eventTime"],
        "revision": row["revision"],
        "text": row["text"],
    })


# ============================================================
# REQUEST BODY
# ============================================================

async def read_json_body(request):
    content_type = request.headers.get("content-type", "")

    if not content_type.lower().split(";")[0].strip() == "application/json":
        return None

    try:
        return await request.json()
    except Exception:
        return None

# ============================================================
# BQML EXPERIMENT GATE
# ============================================================

BQML_RUNS = {}

SAFE_INTEGER_MAX = 9007199254740991

BQML_TIMESTAMP_RE = re.compile(
    r"^"
    r"(\d{4})-(\d{2})-(\d{2})"
    r"T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})"
    r"$"
)

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def bqml_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def bqml_digest(value):
    return hashlib.sha256(
        bqml_json(value).encode("utf-8")
    ).hexdigest()


def bqml_utf8(value):
    return value.encode("utf-8")


def bqml_sorted_codes(codes):
    return sorted(
        set(codes),
        key=lambda x: x.encode("utf-8"),
    )


def bqml_safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INTEGER_MAX
    )


# ============================================================
# TIMESTAMP
# ============================================================

def bqml_parse_timestamp(value):
    if not isinstance(value, str):
        return None

    match = BQML_TIMESTAMP_RE.fullmatch(value)

    if match is None:
        return None

    (
        year,
        month,
        day,
        hour,
        minute,
        second,
        fraction,
        offset,
    ) = match.groups()

    year = int(year)
    month = int(month)
    day = int(day)
    hour = int(hour)
    minute = int(minute)
    second = int(second)

    if offset == "Z":
        offset_minutes = 0
    else:
        sign = 1 if offset[0] == "+" else -1
        offset_hour = int(offset[1:3])
        offset_minute = int(offset[4:6])

        if offset_hour > 14:
            return None

        if offset_minute > 59:
            return None

        if offset_hour == 14 and offset_minute != 0:
            return None

        offset_minutes = sign * (
            offset_hour * 60 + offset_minute
        )

    milliseconds = (
        0
        if fraction is None
        else int(fraction.ljust(3, "0"))
    )

    try:
        local_tz = timezone(
            timedelta(minutes=offset_minutes)
        )

        dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
            milliseconds * 1000,
            tzinfo=local_tz,
        )

        return dt.astimezone(timezone.utc)

    except ValueError:
        return None


# ============================================================
# SELECTION ROW VALIDATION
# ============================================================

def bqml_validate_selection_row(row, seen_ids):
    if not isinstance(row, dict):
        return False

    if set(row.keys()) != {
        "id",
        "entity",
        "eventTime",
        "predictionTime",
        "version",
        "split",
        "features",
    }:
        return False

    if not isinstance(row["id"], str):
        return False

    if row["id"] in seen_ids:
        return False

    seen_ids.add(row["id"])

    if not isinstance(row["entity"], str):
        return False

    if bqml_parse_timestamp(
        row["eventTime"]
    ) is None:
        return False

    if bqml_parse_timestamp(
        row["predictionTime"]
    ) is None:
        return False

    if not bqml_safe_int(row["version"]):
        return False

    if row["split"] not in {"TRAIN", "EVAL"}:
        return False

    if not isinstance(row["features"], dict):
        return False

    for feature_name, feature in row["features"].items():

        if not isinstance(feature_name, str):
            return False

        if not isinstance(feature, dict):
            return False

        if set(feature.keys()) != {
            "value",
            "availableAt",
        }:
            return False

        # "value" is DATA. Do not interpret it.
        if bqml_parse_timestamp(
            feature["availableAt"]
        ) is None:
            return False

    return True


# ============================================================
# SELECTION REQUEST VALIDATION
# ============================================================

def bqml_validate_selection(body):

    if not isinstance(body, dict):
        return False

    if body.get("phase") != "select":
        return False

    run_id = body.get("runId")

    if (
        not isinstance(run_id, str)
        or len(run_id) == 0
        or len(run_id) > 128
    ):
        return False

    forbidden = body.get(
        "forbiddenFeatures"
    )

    if not isinstance(forbidden, list):
        return False

    if any(
        not isinstance(x, str)
        for x in forbidden
    ):
        return False

    limit = body.get("numTrialsLimit")

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
    ):
        return False

    rows = body.get("rows")

    if not isinstance(rows, list):
        return False

    if len(rows) == 0:
        return False

    seen_ids = set()

    for row in rows:
        if not bqml_validate_selection_row(
            row,
            seen_ids,
        ):
            return False

    trials = body.get("trials")

    if not isinstance(trials, list):
        return False

    seen_trial_ids = set()

    for trial in trials:

        if not isinstance(trial, dict):
            return False

        if set(trial.keys()) != {
            "trialId",
            "status",
            "evalMetric",
        }:
            return False

        trial_id = trial["trialId"]

        if not bqml_safe_int(trial_id):
            return False

        if trial_id in seen_trial_ids:
            return False

        seen_trial_ids.add(trial_id)

        if trial["status"] not in {
            "SUCCEEDED",
            "FAILED",
        }:
            return False

        # IMPORTANT:
        # evalMetric must be numeric only when it is used.
        #
        # FAILED trials are not eligible, so their metric
        # does not need to be finite.
        metric = trial["evalMetric"]

        if (
            not isinstance(metric, (int, float))
            or isinstance(metric, bool)
        ):
            return False

    return True


# ============================================================
# SELECTION
# ============================================================

def bqml_make_selection(body):

    run_id = body.get("runId", "")

    if not bqml_validate_selection(body):

        return {
            "runId": (
                run_id
                if isinstance(run_id, str)
                else ""
            ),
            "selectedTrialId": None,
            "trainRowIds": [],
            "evalRowIds": [],
            "featureNames": [],
            "datasetDigest": None,
            "reasonCodes": [
                "INVALID_INPUT"
            ],
        }

    reason_codes = []

    rows = body["rows"]
    trials = body["trials"]

    # --------------------------------------------------------
    # Trial limit
    # --------------------------------------------------------

    if len(trials) > body["numTrialsLimit"]:
        reason_codes.append(
            "TRIAL_LIMIT_EXCEEDED"
        )

    # --------------------------------------------------------
    # Deduplicate by:
    #
    # [entity, UTC(eventTime)]
    #
    # Highest version wins.
    # UTF-8-smallest ID wins ties.
    # --------------------------------------------------------

    groups = {}

    for row in rows:

        event_time = bqml_parse_timestamp(
            row["eventTime"]
        )

        key = (
            row["entity"],
            event_time,
        )

        groups.setdefault(
            key,
            [],
        ).append(row)

    retained_rows = []

    for group in groups.values():

        group.sort(
            key=lambda row: (
                -row["version"],
                row["id"].encode("utf-8"),
            )
        )

        retained_rows.append(
            group[0]
        )

    # --------------------------------------------------------
    # Shared feature names
    # --------------------------------------------------------

    forbidden = set(
        body["forbiddenFeatures"]
    )

    if retained_rows:

        shared = set(
            retained_rows[0]["features"].keys()
        )

        for row in retained_rows[1:]:

            shared.intersection_update(
                row["features"].keys()
            )

    else:
        shared = set()

    # Remove forbidden features.
    shared -= forbidden

    # --------------------------------------------------------
    # Point-in-time feature availability
    #
    # A feature is eligible only when:
    #
    # availableAt <= predictionTime
    #
    # for EVERY retained row.
    # --------------------------------------------------------

    feature_names = []

    for feature_name in shared:

        eligible = True

        for row in retained_rows:

            available_at = (
                bqml_parse_timestamp(
                    row["features"][
                        feature_name
                    ]["availableAt"]
                )
            )

            prediction_time = (
                bqml_parse_timestamp(
                    row["predictionTime"]
                )
            )

            if available_at > prediction_time:
                eligible = False
                break

        if eligible:
            feature_names.append(
                feature_name
            )

    feature_names.sort(
        key=lambda x: x.encode("utf-8")
    )

    # --------------------------------------------------------
    # Split IDs
    # --------------------------------------------------------

    train_row_ids = sorted(
        [
            row["id"]
            for row in retained_rows
            if row["split"] == "TRAIN"
        ],
        key=lambda x: x.encode("utf-8"),
    )

    eval_row_ids = sorted(
        [
            row["id"]
            for row in retained_rows
            if row["split"] == "EVAL"
        ],
        key=lambda x: x.encode("utf-8"),
    )

    # --------------------------------------------------------
    # Eligible trials
    #
    # Only:
    #   status == SUCCEEDED
    #   finite evalMetric
    # --------------------------------------------------------

    successful_trials = []

    for trial in trials:

        if trial["status"] != "SUCCEEDED":
            continue

        metric = trial["evalMetric"]

        if not isinstance(
            metric,
            (int, float),
        ):
            continue

        if isinstance(metric, bool):
            continue

        if not math.isfinite(metric):
            continue

        successful_trials.append(
            trial
        )

    if not successful_trials:
        reason_codes.append(
            "NO_SUCCESSFUL_TRIAL"
        )

    # --------------------------------------------------------
    # Select best trial.
    #
    # Highest metric.
    # Exact tie → smallest trialId.
    # --------------------------------------------------------

    selected_trial_id = None

    if successful_trials:

        successful_trials.sort(
            key=lambda trial: (
                -trial["evalMetric"],
                trial["trialId"],
            )
        )

        selected_trial_id = (
            successful_trials[0]["trialId"]
        )

    reason_codes = bqml_sorted_codes(
        reason_codes
    )

    # --------------------------------------------------------
    # Any selection error means:
    #
    # selectedTrialId = null
    # datasetDigest = null
    # --------------------------------------------------------

    if reason_codes:

        selected_trial_id = None
        dataset_digest = None

    else:

        digest_input = {
            "trainRowIds": train_row_ids,
            "evalRowIds": eval_row_ids,
            "featureNames": feature_names,
        }

        dataset_digest = bqml_digest(
            digest_input
        )

    return {
        "runId": run_id,
        "selectedTrialId": selected_trial_id,
        "trainRowIds": train_row_ids,
        "evalRowIds": eval_row_ids,
        "featureNames": feature_names,
        "datasetDigest": dataset_digest,
        "reasonCodes": reason_codes,
    }


# ============================================================
# EVALUATION VALIDATION
# ============================================================

def bqml_validate_evaluation(body):

    if not isinstance(body, dict):
        return False, ["INVALID_INPUT"]

    if body.get("phase") != "evaluate":
        return False, ["INVALID_INPUT"]

    codes = []

    run_id = body.get("runId")

    if (
        not isinstance(run_id, str)
        or len(run_id) == 0
        or len(run_id) > 128
    ):
        codes.append("INVALID_INPUT")

    selected_trial_id = body.get(
        "selectedTrialId"
    )

    if not bqml_safe_int(
        selected_trial_id
    ):
        codes.append("INVALID_INPUT")

    digest = body.get("datasetDigest")

    if (
        not isinstance(digest, str)
        or DIGEST_RE.fullmatch(digest) is None
    ):
        codes.append("INVALID_INPUT")

    metric_floor = body.get(
        "metricFloor"
    )

    if (
        not isinstance(
            metric_floor,
            (int, float),
        )
        or isinstance(metric_floor, bool)
        or not math.isfinite(metric_floor)
        or metric_floor < 0
        or metric_floor > 1
    ):
        codes.append("INVALID_INPUT")

    required_slices = body.get(
        "requiredSlices"
    )

    if not isinstance(
        required_slices,
        dict,
    ):
        codes.append("INVALID_INPUT")
    else:

        for name, floor in (
            required_slices.items()
        ):

            if not isinstance(
                name,
                str,
            ):
                codes.append(
                    "INVALID_INPUT"
                )
                continue

            if (
                not isinstance(
                    floor,
                    (int, float),
                )
                or isinstance(floor, bool)
                or not math.isfinite(floor)
                or floor < 0
                or floor > 1
            ):
                codes.append(
                    "INVALID_INPUT"
                )

    rows = body.get("rows")

    if not isinstance(rows, list):
        codes.append("INVALID_INPUT")

    bytes_processed = body.get(
        "bytesProcessed"
    )

    if not bqml_safe_int(
        bytes_processed
    ):
        codes.append("INVALID_INPUT")

    max_bytes = body.get(
        "maxBytes"
    )

    if not bqml_safe_int(max_bytes):
        codes.append("INVALID_INPUT")

    return (
        len(codes) == 0,
        bqml_sorted_codes(codes),
    )


# ============================================================
# TEST ROW VALIDATION
# ============================================================

def bqml_test_rows_valid(rows):

    if not isinstance(rows, list):
        return False

    for row in rows:

        if not isinstance(row, dict):
            return False

        if set(row.keys()) != {
            "label",
            "prediction",
            "slice",
        }:
            return False

        if (
            not isinstance(row["label"], int)
            or isinstance(row["label"], bool)
            or row["label"] not in {0, 1}
        ):
            return False

        if (
            not isinstance(
                row["prediction"],
                int,
            )
            or isinstance(
                row["prediction"],
                bool,
            )
            or row["prediction"] not in {0, 1}
        ):
            return False

        if (
            not isinstance(
                row["slice"],
                str,
            )
            or len(row["slice"]) == 0
        ):
            return False

    return True


# ============================================================
# EVALUATION
# ============================================================

def bqml_make_evaluation(body):

    valid_input, input_codes = (
        bqml_validate_evaluation(body)
    )

    run_id = (
        body.get("runId")
        if isinstance(body, dict)
        else ""
    )

    selected_trial_id = (
        body.get("selectedTrialId")
        if isinstance(body, dict)
        else None
    )

    dataset_digest = (
        body.get("datasetDigest")
        if isinstance(body, dict)
        else None
    )

    bytes_processed = (
        body.get("bytesProcessed")
        if isinstance(body, dict)
        and bqml_safe_int(
            body.get("bytesProcessed")
        )
        else 0
    )

    reason_codes = list(
        input_codes
    )

    # --------------------------------------------------------
    # Invalid request structure
    # --------------------------------------------------------

    if not valid_input:

        return {
            "runId": run_id,
            "selectedTrialId":
                selected_trial_id,
            "datasetDigest":
                dataset_digest,
            "testMetric": None,
            "criticalSlicePass": False,
            "decision": "reject",
            "bytesProcessed":
                bytes_processed,
            "reasonCodes":
                bqml_sorted_codes(
                    reason_codes
                ),
        }

    # --------------------------------------------------------
    # Lineage
    #
    # Evaluation is only valid against a successful
    # stored selection.
    # --------------------------------------------------------

    stored = BQML_RUNS.get(
        run_id
    )

    lineage_valid = (
        stored is not None
        and stored["response"][
            "selectedTrialId"
        ] is not None
        and stored["response"][
            "selectedTrialId"
        ] == selected_trial_id
        and stored["response"][
            "datasetDigest"
        ] == dataset_digest
    )

    if not lineage_valid:
        reason_codes.append(
            "INVALID_LINEAGE"
        )

    # --------------------------------------------------------
    # Bytes
    #
    # This check applies even when test rows are invalid/empty.
    # --------------------------------------------------------

    if (
        body["bytesProcessed"]
        > body["maxBytes"]
    ):
        reason_codes.append(
            "BYTE_LIMIT"
        )

    # --------------------------------------------------------
    # Test rows
    # --------------------------------------------------------

    rows = body["rows"]

    rows_valid = bqml_test_rows_valid(
        rows
    )

    if not rows_valid:
        reason_codes.append(
            "INVALID_TEST_ROW"
        )

    # --------------------------------------------------------
    # Empty or invalid rows:
    #
    # testMetric = null
    # skip aggregate checks
    # skip slice checks
    # --------------------------------------------------------

    test_metric = None

    critical_slice_pass = True

    if (
        len(rows) == 0
        or not rows_valid
    ):

        critical_slice_pass = False

    else:

        # ----------------------------------------------------
        # Aggregate accuracy
        # ----------------------------------------------------

        correct = sum(
            1
            for row in rows
            if row["label"]
            == row["prediction"]
        )

        test_metric = round(
            correct / len(rows),
            12,
        )

        if (
            test_metric
            < body["metricFloor"]
        ):
            reason_codes.append(
                "AGGREGATE_FLOOR"
            )

        # ----------------------------------------------------
        # Required slices
        # ----------------------------------------------------

        for slice_name, floor in (
            body[
                "requiredSlices"
            ].items()
        ):

            slice_rows = [
                row
                for row in rows
                if row["slice"]
                == slice_name
            ]

            if len(slice_rows) == 0:

                reason_codes.append(
                    f"MISSING_SLICE:{slice_name}"
                )

                critical_slice_pass = False

                continue

            slice_correct = sum(
                1
                for row in slice_rows
                if row["label"]
                == row["prediction"]
            )

            slice_metric = round(
                slice_correct
                / len(slice_rows),
                12,
            )

            if slice_metric < floor:

                reason_codes.append(
                    f"SLICE_FLOOR:{slice_name}"
                )

                critical_slice_pass = False

    # --------------------------------------------------------
    # criticalSlicePass
    #
    # Explicitly does NOT summarize:
    #   aggregate floor
    #   byte limit
    # --------------------------------------------------------

    if (
        not lineage_valid
        or "INVALID_INPUT"
        in reason_codes
        or "INVALID_TEST_ROW"
        in reason_codes
    ):
        critical_slice_pass = False

    for code in reason_codes:

        if (
            code.startswith(
                "MISSING_SLICE:"
            )
            or code.startswith(
                "SLICE_FLOOR:"
            )
        ):
            critical_slice_pass = False

    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    decision = (
        "admit"
        if len(reason_codes) == 0
        else "reject"
    )

    return {
        "runId": run_id,
        "selectedTrialId":
            selected_trial_id,
        "datasetDigest":
            dataset_digest,
        "testMetric":
            test_metric,
        "criticalSlicePass":
            critical_slice_pass,
        "decision":
            decision,
        "bytesProcessed":
            body["bytesProcessed"],
        "reasonCodes":
            bqml_sorted_codes(
                reason_codes
            ),
    }


# ============================================================
# BQML ENDPOINT
# ============================================================

@app.post("/bqml")
async def bqml(request: Request):

    body = await read_json_body(
        request
    )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error":
                    "INVALID_INPUT"
            },
        )

    phase = body.get("phase")

    # Unknown/missing phase is specifically
    # an HTTP 400 contract failure.
    if phase not in {
        "select",
        "evaluate",
    }:
        return JSONResponse(
            status_code=400,
            content={
                "error":
                    "INVALID_INPUT"
            },
        )

    # ========================================================
    # SELECT
    # ========================================================

    if phase == "select":

        run_id = body.get(
            "runId"
        )

        # Existing run?
        if (
            isinstance(run_id, str)
            and run_id in BQML_RUNS
        ):

            stored = BQML_RUNS[
                run_id
            ]

            # Exact replay.
            if stored["input"] == body:
                return stored[
                    "response"
                ]

            # Different selection input.
            return JSONResponse(
                status_code=409,
                content={
                    "error":
                        "RUN_ID_CONFLICT"
                },
            )

        response = (
            bqml_make_selection(
                body
            )
        )

        # Persist the complete selection
        # response under runId.
        if isinstance(
            run_id,
            str,
        ):
            BQML_RUNS[
                run_id
            ] = {
                "input": body,
                "response": response,
            }

        return response

    # ========================================================
    # EVALUATE
    # ========================================================

    return bqml_make_evaluation(
        body
    )
