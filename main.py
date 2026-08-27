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
# ENDPOINT
# ============================================================

@app.post("/build-corpus")
async def build_corpus(request: Request):

    body = await read_json_body(request)

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if "policy" not in body or "objects" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = body["policy"]
    objects = body["objects"]

    if not isinstance(policy, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(objects, list):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    required_policy = {
        "minTime",
        "maxTime",
        "contaminationThreshold",
    }

    if not required_policy.issubset(policy.keys()):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    threshold = policy["contaminationThreshold"]

    policy_invalid = False

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold < 0
        or threshold > 1
    ):
        policy_invalid = True

    min_time = parse_timestamp(policy["minTime"])
    max_time = parse_timestamp(policy["maxTime"])

    if min_time is None or max_time is None:
        policy_invalid = True

    if (
        min_time is not None
        and max_time is not None
        and min_time > max_time
    ):
        policy_invalid = True

    # ========================================================
    # OBJECT PROCESSING
    # ========================================================

    rejected_objects = {}
    lineage = []
    candidates = []

    for obj in objects:

        uri = (
            obj.get("uri")
            if isinstance(obj, dict)
            else None
        )

        rows, object_reasons = validate_object(obj)

        if object_reasons:

            key = (
                uri
                if isinstance(uri, str)
                else None
            )

            if key not in rejected_objects:
                rejected_objects[key] = set()

            rejected_objects[key].update(
                object_reasons
            )

            continue

        lineage.append({
            "uri": obj["uri"],
            "generation": obj["generation"],
            "crc32c": obj["crc32c"],
            "schemaId": obj["schemaId"],
        })

        for raw_row in rows:

            candidates.append({
                "row": canonical_row(raw_row),
                "uri": obj["uri"],
                "generation": obj["generation"],
                "crc32c": obj["crc32c"],
                "schemaId": obj["schemaId"],
            })

    # ========================================================
    # DEDUPLICATION
    # ========================================================

    groups = {}

    for candidate in candidates:

        row = candidate["row"]

        key = (
            row["entity"],
            row["eventTime"],
            row["text"],
        )

        groups.setdefault(key, []).append(candidate)

    retained = []
    rejected_rows = {}

    for group in groups.values():

        group.sort(
            key=lambda candidate: (
                -candidate["row"]["revision"],
                utf8(candidate["row"]["id"]),
            )
        )

        winner = group[0]

        retained.append(winner)

        for loser in group[1:]:

            loser_id = loser["row"]["id"]

            rejected_rows.setdefault(
                loser_id,
                set(),
            ).add("DUPLICATE")

    # ========================================================
    # POLICY / WINDOW
    # ========================================================

    filtered = []

    for candidate in retained:

        row = candidate["row"]
        row_id = row["id"]

        if policy_invalid:

            rejected_rows.setdefault(
                row_id,
                set(),
            ).add("POLICY_INVALID")

            continue

        event_time = parse_timestamp(
            row["eventTime"]
        )

        if (
            event_time < min_time
            or event_time > max_time
        ):

            rejected_rows.setdefault(
                row_id,
                set(),
            ).add("OUT_OF_WINDOW")

            continue

        filtered.append(candidate)

    # ========================================================
    # SPLITTING
    # ========================================================

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for candidate in filtered:

        entity_bytes = candidate["row"][
            "entity"
        ].encode("utf-8")

        digest = hashlib.sha256(
            entity_bytes
        ).digest()

        bucket = digest[0] % 10

        if bucket <= 5:
            split = "train"
        elif bucket <= 7:
            split = "validation"
        else:
            split = "test"

        candidate["split"] = split
        splits[split].append(candidate)

    # ========================================================
    # CONTAMINATION
    # ========================================================

    train_sets = [
        unicode_word_set(
            candidate["row"]["text"]
        )
        for candidate in splits["train"]
    ]

    if not policy_invalid:

        for split_name in (
            "validation",
            "test",
        ):

            survivors = []

            for candidate in splits[split_name]:

                words = unicode_word_set(
                    candidate["row"]["text"]
                )

                contaminated = False

                for train_words in train_sets:

                    if (
                        jaccard(
                            words,
                            train_words,
                        )
                        >= threshold
                    ):
                        contaminated = True
                        break

                if contaminated:

                    rejected_rows.setdefault(
                        candidate["row"]["id"],
                        set(),
                    ).add(
                        "TRAIN_CONTAMINATION"
                    )

                else:
                    survivors.append(candidate)

            splits[split_name] = survivors

    # ========================================================
    # SORT SPLITS
    # ========================================================

    for split_name in splits:

        splits[split_name].sort(
            key=lambda candidate: (
                utf8(candidate["row"]["id"]),
                utf8(row_json(candidate["row"])),
            )
        )

    # ========================================================
    # DIGESTS
    # ========================================================

    digests = {}

    for split_name in (
        "train",
        "validation",
        "test",
    ):

        payload = b"".join(
            (
                row_json(candidate["row"])
                + "\n"
            ).encode("utf-8")
            for candidate in splits[split_name]
        )

        digests[split_name] = hashlib.sha256(
            payload
        ).hexdigest()

    # ========================================================
    # REJECTED OBJECTS
    # ========================================================

    rejected_object_list = []

    for uri, reasons in rejected_objects.items():

        rejected_object_list.append({
            "uri": uri,
            "reasonCodes": sorted_reason_codes(
                reasons
            ),
        })

    rejected_object_list.sort(
        key=lambda item: (
            utf8(item["uri"])
            if isinstance(item["uri"], str)
            else b"",
            utf8(compact_json(item)),
        )
    )

    # ========================================================
    # REJECTED ROWS
    # ========================================================

    rejected_row_list = []

    for row_id, reasons in rejected_rows.items():

        rejected_row_list.append({
            "id": row_id,
            "reasonCodes": sorted_reason_codes(
                reasons
            ),
        })

    rejected_row_list.sort(
        key=lambda item: (
            utf8(item["id"]),
            utf8(compact_json(item)),
        )
    )

    # ========================================================
    # LINEAGE
    # ========================================================

    lineage.sort(
        key=lambda item: (
            utf8(item["uri"]),
            utf8(compact_json(item)),
        )
    )

    # ========================================================
    # RESPONSE
    # ========================================================

    return {
        "splits": {
            "train": [
                candidate["row"]
                for candidate in splits["train"]
            ],
            "validation": [
                candidate["row"]
                for candidate in splits["validation"]
            ],
            "test": [
                candidate["row"]
                for candidate in splits["test"]
            ],
        },
        "rejectedObjects": rejected_object_list,
        "rejectedRows": rejected_row_list,
        "digests": digests,
        "lineage": lineage,
    }
def validate_bqml_selection(body):
    """
    Validate the structural contract for a selection request.

    Returns:
        (True, []) when valid
        (False, ["INVALID_INPUT"]) when malformed
    """

    if not isinstance(body, dict):
        return False, ["INVALID_INPUT"]

    if body.get("phase") != "select":
        return False, ["INVALID_INPUT"]

    # --------------------------------------------------------
    # runId
    # --------------------------------------------------------

    run_id = body.get("runId")

    if (
        not isinstance(run_id, str)
        or len(run_id) == 0
        or len(run_id) > 128
    ):
        return False, ["INVALID_INPUT"]

    # --------------------------------------------------------
    # forbiddenFeatures
    # --------------------------------------------------------

    forbidden = body.get("forbiddenFeatures")

    if not isinstance(forbidden, list):
        return False, ["INVALID_INPUT"]

    if any(
        not isinstance(feature, str)
        for feature in forbidden
    ):
        return False, ["INVALID_INPUT"]

    # --------------------------------------------------------
    # numTrialsLimit
    # --------------------------------------------------------

    limit = body.get("numTrialsLimit")

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
    ):
        return False, ["INVALID_INPUT"]

    # --------------------------------------------------------
    # rows
    # --------------------------------------------------------

    rows = body.get("rows")

    if not isinstance(rows, list) or len(rows) == 0:
        return False, ["INVALID_INPUT"]

    row_ids = set()

    for row in rows:

        if not isinstance(row, dict):
            return False, ["INVALID_INPUT"]

        if set(row.keys()) != {
            "id",
            "entity",
            "eventTime",
            "predictionTime",
            "version",
            "split",
            "features",
        }:
            return False, ["INVALID_INPUT"]

        # ID
        if not isinstance(row["id"], str):
            return False, ["INVALID_INPUT"]

        if row["id"] in row_ids:
            return False, ["INVALID_INPUT"]

        row_ids.add(row["id"])

        # Entity
        if not isinstance(row["entity"], str):
            return False, ["INVALID_INPUT"]

        # eventTime
        if (
            bqml_parse_timestamp(
                row["eventTime"]
            )
            is None
        ):
            return False, ["INVALID_INPUT"]

        # predictionTime
        if (
            bqml_parse_timestamp(
                row["predictionTime"]
            )
            is None
        ):
            return False, ["INVALID_INPUT"]

        # version
        if not bqml_valid_safe_integer(
            row["version"]
        ):
            return False, ["INVALID_INPUT"]

        # split
        if row["split"] not in {
            "TRAIN",
            "EVAL",
        }:
            return False, ["INVALID_INPUT"]

        # features
        if not isinstance(
            row["features"],
            dict,
        ):
            return False, ["INVALID_INPUT"]

        for feature_name, feature in (
            row["features"].items()
        ):

            if not isinstance(
                feature_name,
                str,
            ):
                return False, ["INVALID_INPUT"]

            if not isinstance(
                feature,
                dict,
            ):
                return False, ["INVALID_INPUT"]

            if set(feature.keys()) != {
                "value",
                "availableAt",
            }:
                return False, ["INVALID_INPUT"]

            if (
                bqml_parse_timestamp(
                    feature["availableAt"]
                )
                is None
            ):
                return False, ["INVALID_INPUT"]

    # --------------------------------------------------------
    # trials
    # --------------------------------------------------------

    trials = body.get("trials")

    if not isinstance(trials, list):
        return False, ["INVALID_INPUT"]

    trial_ids = set()

    for trial in trials:

        if not isinstance(trial, dict):
            return False, ["INVALID_INPUT"]

        if set(trial.keys()) != {
            "trialId",
            "status",
            "evalMetric",
        }:
            return False, ["INVALID_INPUT"]

        trial_id = trial["trialId"]

        if not bqml_valid_safe_integer(
            trial_id
        ):
            return False, ["INVALID_INPUT"]

        if trial_id in trial_ids:
            return False, ["INVALID_INPUT"]

        trial_ids.add(trial_id)

        if trial["status"] not in {
            "SUCCEEDED",
            "FAILED",
        }:
            return False, ["INVALID_INPUT"]

        metric = trial["evalMetric"]

        if (
            not isinstance(
                metric,
                (int, float),
            )
            or isinstance(metric, bool)
        ):
            return False, ["INVALID_INPUT"]

    return True, []


def bqml_select(body):

    valid, _ = validate_bqml_selection(body)

    run_id = body.get("runId")

    if not valid:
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

    rows = body["rows"]
    trials = body["trials"]

    reason_codes = []

    # ========================================================
    # TRIAL LIMIT
    # ========================================================

    if len(trials) > body["numTrialsLimit"]:
        reason_codes.append(
            "TRIAL_LIMIT_EXCEEDED"
        )

    # ========================================================
    # DEDUPLICATE BY:
    #
    # [entity, UTC(eventTime)]
    #
    # Highest version wins.
    # UTF-8-smallest ID breaks ties.
    # ========================================================

    grouped = {}

    for row in rows:

        event_time = bqml_parse_timestamp(
            row["eventTime"]
        )

        key = (
            row["entity"],
            event_time,
        )

        grouped.setdefault(
            key,
            [],
        ).append(row)

    retained_rows = []

    for group in grouped.values():

        group.sort(
            key=lambda row: (
                -row["version"],
                row["id"].encode("utf-8"),
            )
        )

        retained_rows.append(
            group[0]
        )

    # ========================================================
    # SHARED FEATURES
    #
    # Feature must:
    # 1. exist in EVERY retained row
    # 2. not be forbidden
    # 3. be point-in-time safe for EVERY row
    # ========================================================

    forbidden = set(
        body["forbiddenFeatures"]
    )

    if retained_rows:

        shared_features = set(
            retained_rows[0]["features"].keys()
        )

        for row in retained_rows[1:]:

            shared_features &= set(
                row["features"].keys()
            )

    else:
        shared_features = set()

    shared_features -= forbidden

    eligible_features = []

    for feature_name in shared_features:

        point_in_time_safe = True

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
                point_in_time_safe = False
                break

        if point_in_time_safe:
            eligible_features.append(
                feature_name
            )

    feature_names = sorted(
        eligible_features,
        key=lambda name:
            name.encode("utf-8"),
    )

    # ========================================================
    # TRAIN / EVAL IDS
    # ========================================================

    train_row_ids = sorted(
        [
            row["id"]
            for row in retained_rows
            if row["split"] == "TRAIN"
        ],
        key=lambda value:
            value.encode("utf-8"),
    )

    eval_row_ids = sorted(
        [
            row["id"]
            for row in retained_rows
            if row["split"] == "EVAL"
        ],
        key=lambda value:
            value.encode("utf-8"),
    )

    # ========================================================
    # SUCCESSFUL FINITE TRIALS
    # ========================================================

    successful_trials = []

    for trial in trials:

        if trial["status"] != "SUCCEEDED":
            continue

        metric = trial["evalMetric"]

        if not math.isfinite(metric):
            continue

        successful_trials.append(
            trial
        )

    # ========================================================
    # NO SUCCESSFUL TRIAL
    # ========================================================

    if not successful_trials:

        reason_codes.append(
            "NO_SUCCESSFUL_TRIAL"
        )

    # ========================================================
    # SELECT BEST TRIAL
    #
    # Highest metric.
    # Exact tie → smallest trialId.
    # ========================================================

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

    # ========================================================
    # DETERMINISTIC OUTPUT
    # ========================================================

    reason_codes = sorted_reason_codes(
        reason_codes
    )

    if reason_codes:

        selected_trial_id = None
        dataset_digest = None

    else:

        digest_payload = {
            "trainRowIds": train_row_ids,
            "evalRowIds": eval_row_ids,
            "featureNames": feature_names,
        }

        dataset_digest = bqml_digest(
            digest_payload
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
