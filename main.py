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
    # ============================================================
# BQML EXPERIMENT GATE
# ============================================================

BQML_RUNS = {}


SAFE_INTEGER_MAX = 9007199254740991

TIMESTAMP_RE_BQML = re.compile(
    r"^"
    r"(\d{4})-(\d{2})-(\d{2})"
    r"T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})"
    r"$"
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def bqml_valid_safe_integer(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INTEGER_MAX
    )


def bqml_parse_timestamp(value):
    if not isinstance(value, str):
        return None

    match = TIMESTAMP_RE_BQML.fullmatch(value)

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


def bqml_timestamp_key(value):
    dt = bqml_parse_timestamp(value)

    if dt is None:
        return None

    return dt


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


def bqml_invalid_input_response():
    return JSONResponse(
        status_code=400,
        content={"error": "INVALID_INPUT"},
    )


# ============================================================
# SELECTION VALIDATION
# ============================================================

def validate_bqml_selection(body):
    errors = []

    if not isinstance(body, dict):
        return False, errors

    if body.get("phase") != "select":
        return False, errors

    run_id = body.get("runId")

    if (
        not isinstance(run_id, str)
        or len(run_id) == 0
        or len(run_id) > 128
    ):
        errors.append("INVALID_INPUT")

    forbidden = body.get("forbiddenFeatures")

    if not isinstance(forbidden, list):
        errors.append("INVALID_INPUT")
    elif any(not isinstance(x, str) for x in forbidden):
        errors.append("INVALID_INPUT")

    limit = body.get("numTrialsLimit")

    if not (
        isinstance(limit, int)
        and not isinstance(limit, bool)
        and limit > 0
    ):
        errors.append("INVALID_INPUT")

    rows = body.get("rows")

    if not isinstance(rows, list) or len(rows) == 0:
        errors.append("INVALID_INPUT")
    else:
        seen_ids = set()

        for row in rows:

            if not isinstance(row, dict):
                errors.append("INVALID_INPUT")
                continue

            required = {
                "id",
                "entity",
                "eventTime",
                "predictionTime",
                "version",
                "split",
                "features",
            }

            if set(row.keys()) != required:
                errors.append("INVALID_INPUT")
                continue

            if not isinstance(row["id"], str):
                errors.append("INVALID_INPUT")
            elif row["id"] in seen_ids:
                errors.append("INVALID_INPUT")
            else:
                seen_ids.add(row["id"])

            if not isinstance(row["entity"], str):
                errors.append("INVALID_INPUT")

            if bqml_parse_timestamp(row["eventTime"]) is None:
                errors.append("INVALID_INPUT")

            if bqml_parse_timestamp(row["predictionTime"]) is None:
                errors.append("INVALID_INPUT")

            if not bqml_valid_safe_integer(row["version"]):
                errors.append("INVALID_INPUT")

            if row["split"] not in {"TRAIN", "EVAL"}:
                errors.append("INVALID_INPUT")

            if not isinstance(row["features"], dict):
                errors.append("INVALID_INPUT")
            else:
                for feature in row["features"].values():

                    if not isinstance(feature, dict):
                        errors.append("INVALID_INPUT")
                        continue

                    if set(feature.keys()) != {
                        "value",
                        "availableAt",
                    }:
                        errors.append("INVALID_INPUT")
                        continue

                    if bqml_parse_timestamp(
                        feature["availableAt"]
                    ) is None:
                        errors.append("INVALID_INPUT")

        # entity/eventTime deduplication is performed later.

    trials = body.get("trials")

    if not isinstance(trials, list):
        errors.append("INVALID_INPUT")
    else:
        seen_trials = set()

        for trial in trials:

            if not isinstance(trial, dict):
                errors.append("INVALID_INPUT")
                continue

            if set(trial.keys()) != {
                "trialId",
                "status",
                "evalMetric",
            }:
                errors.append("INVALID_INPUT")
                continue

            trial_id = trial["trialId"]

            if not bqml_valid_safe_integer(trial_id):
                errors.append("INVALID_INPUT")
            elif trial_id in seen_trials:
                errors.append("INVALID_INPUT")
            else:
                seen_trials.add(trial_id)

            if trial["status"] not in {
                "SUCCEEDED",
                "FAILED",
            }:
                errors.append("INVALID_INPUT")

            metric = trial["evalMetric"]

            if (
                not isinstance(metric, (int, float))
                or isinstance(metric, bool)
            ):
                errors.append("INVALID_INPUT")

    return len(errors) == 0, errors


# ============================================================
# SELECTION
# ============================================================

def bqml_select(body):

    valid, _ = validate_bqml_selection(body)

    run_id = body.get("runId")

    # --------------------------------------------------------
    # Contract validation
    # --------------------------------------------------------

    if not valid:

        return {
            "runId": run_id if isinstance(run_id, str) else "",
            "selectedTrialId": None,
            "trainRowIds": [],
            "evalRowIds": [],
            "featureNames": [],
            "datasetDigest": None,
            "reasonCodes": ["INVALID_INPUT"],
        }

    rows = body["rows"]
    trials = body["trials"]

    # --------------------------------------------------------
    # Trial limit
    # --------------------------------------------------------

    reason_codes = []

    if len(trials) > body["numTrialsLimit"]:
        reason_codes.append("TRIAL_LIMIT_EXCEEDED")

    # --------------------------------------------------------
    # Deduplicate rows
    # --------------------------------------------------------

    grouped = {}

    for row in rows:

        event_dt = bqml_timestamp_key(
            row["eventTime"]
        )

        key = (
            row["entity"],
            event_dt,
        )

        grouped.setdefault(key, []).append(row)

    retained_rows = []

    for group in grouped.values():

        group.sort(
            key=lambda row: (
                -row["version"],
                row["id"].encode("utf-8"),
            )
        )

        retained_rows.append(group[0])

    # --------------------------------------------------------
    # Feature eligibility
    # --------------------------------------------------------

    forbidden = set(body["forbiddenFeatures"])

    feature_sets = [
        set(row["features"].keys())
        for row in retained_rows
    ]

    if feature_sets:
        eligible_features = set.intersection(
            *feature_sets
        )
    else:
        eligible_features = set()

    eligible_features -= forbidden

    for feature_name in list(eligible_features):

        eligible = True

        for row in retained_rows:

            available_at = bqml_parse_timestamp(
                row["features"][feature_name][
                    "availableAt"
                ]
            )

            prediction_time = bqml_parse_timestamp(
                row["predictionTime"]
            )

            if available_at > prediction_time:
                eligible = False
                break

        if not eligible:
            eligible_features.remove(
                feature_name
            )

    feature_names = sorted(
        eligible_features,
        key=lambda x: x.encode("utf-8"),
    )

    # --------------------------------------------------------
    # TRAIN / EVAL IDs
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
    # Successful finite trials
    # --------------------------------------------------------

    successful = []

    for trial in trials:

        if trial["status"] != "SUCCEEDED":
            continue

        metric = trial["evalMetric"]

        if not isinstance(metric, (int, float)):
            continue

        if not math.isfinite(metric):
            continue

        successful.append(trial)

    if not successful:
        reason_codes.append(
            "NO_SUCCESSFUL_TRIAL"
        )

    # --------------------------------------------------------
    # Select trial
    # --------------------------------------------------------

    selected_trial_id = None

    if successful:

        successful.sort(
            key=lambda trial: (
                -trial["evalMetric"],
                trial["trialId"],
            )
        )

        selected_trial_id = successful[0][
            "trialId"
        ]

    reason_codes = sorted_reason_codes(
        reason_codes
    )

    if reason_codes:
        dataset_digest = None
        selected_trial_id = None

    else:

        digest_payload = {
            "trainRowIds": train_row_ids,
            "evalRowIds": eval_row_ids,
            "featureNames": feature_names,
        }

        dataset_digest = bqml_digest(
            digest_payload
        )

    response = {
        "runId": run_id,
        "selectedTrialId": selected_trial_id,
        "trainRowIds": train_row_ids,
        "evalRowIds": eval_row_ids,
        "featureNames": feature_names,
        "datasetDigest": dataset_digest,
        "reasonCodes": reason_codes,
    }

    return response


# ============================================================
# EVALUATION VALIDATION
# ============================================================

def validate_bqml_evaluation(body):

    errors = []

    if not isinstance(body, dict):
        return False

    if body.get("phase") != "evaluate":
        return False

    if (
        not isinstance(body.get("runId"), str)
        or not body["runId"]
        or len(body["runId"]) > 128
    ):
        errors.append("INVALID_INPUT")

    if not bqml_valid_safe_integer(
        body.get("selectedTrialId")
    ):
        errors.append("INVALID_INPUT")

    digest = body.get("datasetDigest")

    if (
        not isinstance(digest, str)
        or HEX64_RE.fullmatch(digest) is None
    ):
        errors.append("INVALID_INPUT")

    metric_floor = body.get("metricFloor")

    if (
        not isinstance(metric_floor, (int, float))
        or isinstance(metric_floor, bool)
        or not math.isfinite(metric_floor)
        or metric_floor < 0
        or metric_floor > 1
    ):
        errors.append("INVALID_INPUT")

    required_slices = body.get(
        "requiredSlices"
    )

    if not isinstance(required_slices, dict):
        errors.append("INVALID_INPUT")
    else:
        for name, floor in required_slices.items():

            if not isinstance(name, str):
                errors.append("INVALID_INPUT")
                continue

            if (
                not isinstance(floor, (int, float))
                or isinstance(floor, bool)
                or not math.isfinite(floor)
                or floor < 0
                or floor > 1
            ):
                errors.append("INVALID_INPUT")

    rows = body.get("rows")

    if not isinstance(rows, list):
        errors.append("INVALID_INPUT")
    else:

        for row in rows:

            if not isinstance(row, dict):
                errors.append("INVALID_TEST_ROW")
                continue

            if set(row.keys()) != {
                "label",
                "prediction",
                "slice",
            }:
                errors.append("INVALID_TEST_ROW")
                continue

            if row["label"] not in {0, 1}:
                errors.append("INVALID_TEST_ROW")

            if row["prediction"] not in {0, 1}:
                errors.append("INVALID_TEST_ROW")

            if (
                not isinstance(row["slice"], str)
                or row["slice"] == ""
            ):
                errors.append("INVALID_TEST_ROW")

    bytes_processed = body.get(
        "bytesProcessed"
    )
    max_bytes = body.get("maxBytes")

    if not bqml_valid_safe_integer(
        bytes_processed
    ):
        errors.append("INVALID_INPUT")

    if not bqml_valid_safe_integer(
        max_bytes
    ):
        errors.append("INVALID_INPUT")

    return (
        len(errors) == 0,
        sorted_reason_codes(errors),
    )


# ============================================================
# EVALUATION
# ============================================================

def bqml_evaluate(body):

    basic_valid, validation_codes = (
        validate_bqml_evaluation(body)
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
        and isinstance(
            body.get("bytesProcessed"),
            int,
        )
        else 0
    )

    reason_codes = list(validation_codes)

    # --------------------------------------------------------
    # Invalid basic input
    # --------------------------------------------------------

    if not basic_valid:

        return {
            "runId": run_id,
            "selectedTrialId": selected_trial_id,
            "datasetDigest": dataset_digest,
            "testMetric": None,
            "criticalSlicePass": False,
            "decision": "reject",
            "bytesProcessed": bytes_processed,
            "reasonCodes": sorted_reason_codes(
                reason_codes
            ),
        }

    # --------------------------------------------------------
    # Lineage
    # --------------------------------------------------------

    stored = BQML_RUNS.get(run_id)

    if (
        stored is None
        or stored["selectedTrialId"]
        != selected_trial_id
        or stored["datasetDigest"]
        != dataset_digest
        or stored["selectedTrialId"] is None
    ):
        reason_codes.append(
            "INVALID_LINEAGE"
        )

    rows = body["rows"]

    required_slices = body[
        "requiredSlices"
    ]

    test_metric = None
    critical_slice_pass = True

    # --------------------------------------------------------
    # Test rows
    # --------------------------------------------------------

    invalid_test_row = False

    for row in rows:

        if not isinstance(row, dict):
            invalid_test_row = True
            continue

        if set(row.keys()) != {
            "label",
            "prediction",
            "slice",
        }:
            invalid_test_row = True
            continue

        if row["label"] not in {0, 1}:
            invalid_test_row = True

        if row["prediction"] not in {0, 1}:
            invalid_test_row = True

        if (
            not isinstance(row["slice"], str)
            or row["slice"] == ""
        ):
            invalid_test_row = True

    if invalid_test_row:
        reason_codes.append(
            "INVALID_TEST_ROW"
        )

    # --------------------------------------------------------
    # Empty / invalid rows
    # --------------------------------------------------------

    if len(rows) == 0 or invalid_test_row:

        test_metric = None
        critical_slice_pass = False

    else:

        # ----------------------------------------------------
        # Aggregate accuracy
        # ----------------------------------------------------

        correct = sum(
            row["label"] == row["prediction"]
            for row in rows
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
            required_slices.items()
        ):

            slice_rows = [
                row
                for row in rows
                if row["slice"] == slice_name
            ]

            if not slice_rows:

                reason_codes.append(
                    f"MISSING_SLICE:{slice_name}"
                )

                critical_slice_pass = False
                continue

            slice_correct = sum(
                row["label"] == row["prediction"]
                for row in slice_rows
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
    # Byte gate
    # --------------------------------------------------------

    if (
        body["bytesProcessed"]
        > body["maxBytes"]
    ):
        reason_codes.append(
            "BYTE_LIMIT"
        )

    # --------------------------------------------------------
    # Critical slice result
    # --------------------------------------------------------

    if (
        "INVALID_LINEAGE" in reason_codes
        or "INVALID_INPUT" in reason_codes
        or "INVALID_TEST_ROW" in reason_codes
    ):
        critical_slice_pass = False

    for code in reason_codes:

        if code.startswith(
            "MISSING_SLICE:"
        ) or code.startswith(
            "SLICE_FLOOR:"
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
        "selectedTrialId": selected_trial_id,
        "datasetDigest": dataset_digest,
        "testMetric": test_metric,
        "criticalSlicePass": critical_slice_pass,
        "decision": decision,
        "bytesProcessed": body["bytesProcessed"],
        "reasonCodes": sorted_reason_codes(
            reason_codes
        ),
    }


# ============================================================
# BQML ENDPOINT
# ============================================================

@app.post("/bqml")
async def bqml(request: Request):

    body = await read_json_body(request)

    if not isinstance(body, dict):
        return bqml_invalid_input_response()

    phase = body.get("phase")

    if phase not in {
        "select",
        "evaluate",
    }:
        return bqml_invalid_input_response()

    # --------------------------------------------------------
    # SELECT
    # --------------------------------------------------------

    if phase == "select":

        run_id = body.get("runId")

        # Calculate candidate response first.
        response = bqml_select(body)

        if (
            isinstance(run_id, str)
            and run_id in BQML_RUNS
        ):

            stored = BQML_RUNS[run_id]

            # Identical replay.
            if stored["input"] == body:
                return stored["response"]

            # Same run ID, different selection input.
            return JSONResponse(
                status_code=409,
                content={
                    "error": "RUN_ID_CONFLICT"
                },
            )

        if isinstance(run_id, str):
            BQML_RUNS[run_id] = {
                "input": body,
                "response": response,
                "selectedTrialId":
                    response[
                        "selectedTrialId"
                    ],
                "datasetDigest":
                    response[
                        "datasetDigest"
                    ],
            }

        return response

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    return bqml_evaluate(body)
