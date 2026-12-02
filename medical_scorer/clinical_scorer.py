"""Reference-first clinical vocabulary correction with explicit collision rules.

No model voting, fuzzy medication correction or clinical safety claim. The
reference vocabulary/policy is frozen before model output scoring begins.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import json, re
from bisect import bisect_left, bisect_right
import jiwer
import clinical_core as previous

VERSION = "clinical-vocabulary-v3.3.0-en"
# Misspellings remain detectable transcription errors, not medical gold terms.
BLOCK = set(previous.REFERENCE_ONLY_TOKEN_MAP) | {
    "straightaway",
    "nightly",
    "urgent",
    "efficacy",
    "potency",
    "adolescent",
    "admissions",
    "examining",
    "unprotected",
    "preventive",
    "hydrogen",
    "sulfur",
    "mcg",
}
BLOCK |= {
    x for x in previous.get_medical_terms() if previous.get_term_category(x) is None
} - {"lightheaded"}
PENDING_PRODUCTS = {x.casefold() for x in previous.REFERENCE_PRODUCTS}
PENDING_SOURCE_LABELS = {"copraemia", "disbiosis", "pruritis"}
# Keep product names with uncertain identity/spelling out of the named-drug
# score, but preserve an explicit literal-fidelity diagnostic for all of them.
DRUGS = {x.casefold() for x in previous.NAMED_DRUGS} - PENDING_PRODUCTS - {"modulite"}
DRUGS |= set(
    """gabapentin cefepime escitalopram cetirizine pantoprazol alprazolam azathioprine amlodipine mebeverine ezetimibe ketamine efavirenz dotatate methadone carvedilol moexipril valacyclovir aripiprazole cephalexin progesterone ceftazidime roflumilast mirtazapine hydrochlorothiazide pioglitazone sulfamethoxazole gliclazide methyldopa sertraline chlorpheniramine moxifloxacin albuterol sulfasalazine metoprolol azithromycin guaifenesin clopidogrel mesalamine celecoxib colchicine lamotrigine digoxin phentermine clonidine dexamethasone propoxyphene doxycycline fexofenadine hydroxychloroquine ribavirin tamsulosin benazepril metronidazole oxybutynin clobetasol spironolactone clonazepam paroxetine sotalol cefotaxime cefoxitin beclometasone clarithromycin piracetam epinephrine paclitaxel reserpine amitriptyline roxithromycin cefixime""".split()
)
DRUGS.add("penicillin v")
# Broader registry candidates which are foods, elements, amino acids, fragments
# or supplements are not automatically classified as named medicines.
REJECTED_DRUG_CANDIDATES = set(
    """cranberry juice|acetamide|pentane|tyrosine|histamine|valine|mesylate|pyrithione|heroin|sucralose|barium|serine|chlorophyllin|resveratrol|methionine|menthol|lutein|glutarate|gabapentine""".split(
        "|"
    )
)

# Ordinary words/short acronyms require local clinical context. These rules
# apply symmetrically; "Today" is never imported as an RxNorm drug brand.
CONTEXT = {
    "test": "blood urine pregnancy allergy covid swab pcr thyroid antibody hiv glucose stool clinical medical diabetes cholesterol screening",
    "fluid": "drink drinking hydrated hydration dehydration intravenous iv urine waterworks kidney hospital",
    "emergency": "hospital ambulance medical department patient chest breath pain",
    "discharge": "hospital patient wound vaginal vagina penis urethral urethra mucus blood nipple",
    "supplement": "vitamin iron calcium mineral dietary diet nutrition",
    "gas": "bowel abdomen abdominal stomach intestine colon hepatic echoic",
    "node": "lymph lymphatic lymphatics swollen biopsy axillary hilar mediastinal",
    "cord": "spinal spine cervical lumbar thoracic umbilical",
    "disc": "spine spinal cervical lumbar thoracic herniation degenerative",
    "compression": "spine spinal cord nerve fracture vertebral",
    "mass": "tumour tumor cancer lung breast renal abdominal lesion biopsy",
    "acute": "pain infection disease symptoms onset cough fever asthma renal heart",
    "recurrent": "infection infections pain symptom symptoms cancer asthma fever",
    "generalized": "weakness pain rash oedema edema seizure",
    "superficial": "wound skin lesion vein tissue infection",
    "conductive": "hearing loss ear deafness",
    "basal": "insulin basalcell carcinoma lung chest infiltrate opacity",
    "molecular": "pathology diagnostic diagnostics genetics genetic cancer biology",
    "cellular": "pathology tumour tumor cancer cell immune biology",
    "distress": "respiratory breathing breath chest pain patient clinical",
    "aggression": "patient dementia psychiatric bipolar manic behaviour behavior",
    "agitation": "patient psychiatric anxiety panic mania sedation",
    "nonspecific": "symptoms findings changes opacity infiltrate pain rash",
    "operative": "surgery surgical procedure incision resection postoperative hartsmann",
    "pressure": "blood systolic diastolic hypertension arterial intracranial",
    "iron": "blood serum ferritin supplement deficiency anaemia anemia",
    "oxygen": "blood saturation therapy lung lungs hypoxia breathing nasal",
    "arm": "left right pain weak weakness fracture wrist shoulder numbness",
    "hand": "left right pain weakness fracture wrist numbness injury tingling",
    "leg": "left right pain weak weakness fracture knee ankle numbness",
    "foot": "left right pain ankle toe swelling injury fracture",
    "hip": "left right pain joint replacement fracture bone osteoporosis",
    "back": "pain ache spine spinal lumbar lower upper injury",
    "head": "pain headache injury trauma scan ct mri",
    "eye": "vision visual retina retinal ophthalmologist pain conjunctivitis",
    "ear": "hearing loss tinnitus otitis pain discharge infection",
    "neck": "pain swelling thyroid cervical injury lymph",
    "left": "arm hand leg foot hip back eye ear neck knee lung kidney wrist femur",
    "right": "arm hand leg foot hip back eye ear neck knee lung kidney wrist femur",
    "ct": "scan chest abdomen pelvis head brain cardiac contrast thoracic imaging",
    "iv": "intravenous infusion cannula penicillin antibiotic dose fluid fluids",
    "er": "emergency hospital department admission",
    "mi": "myocardial infarction cardiac heart",
    "ms": "multiple sclerosis neurological neurology",
    "lab": "blood test tests result results thyroid glucose hospital laboratory",
    "specialist": "medical hospital referral physician doctor clinic endocrinology",
}
CONTEXT.update(
    {
        plural: CONTEXT[singular]
        for plural, singular in [
            ("tests", "test"),
            ("fluids", "fluid"),
            ("supplements", "supplement"),
            ("arms", "arm"),
            ("hands", "hand"),
            ("legs", "leg"),
            ("feet", "foot"),
            ("hips", "hip"),
            ("eyes", "eye"),
            ("ears", "ear"),
        ]
    }
)
CONTEXT["acutely"] = CONTEXT["acute"]
CONTEXT["specialists"] = CONTEXT["specialist"]
DENY = {
    "joint": {"venture", "ventures", "committee"},
    "depression": {"economic", "economy", "market", "recession"},
    "stroke": {"swim", "swimming", "paint", "painting", "rowing"},
    "heart": {"company", "business", "debate"},
}
SPELLING = {
    "nevus": "naevus",
    "hemoglobin": "haemoglobin",
    "hematocrit": "haematocrit",
    "anemia": "anaemia",
    "tumor": "tumour",
    "tumors": "tumours",
    "edema": "oedema",
    "esophagus": "oesophagus",
    "hyperglycemia": "hyperglycaemia",
    "fetal": "foetal",
    "orthopedic": "orthopaedic",
    "anesthesia": "anaesthesia",
}
INFLECTIONS = {
    a: b
    for a, b in [
        pair.split(":")
        for pair in "nodes:node opacities:opacity effusions:effusion lesions:lesion fractures:fracture tumours:tumour cancers:cancer veins:vein arteries:artery cells:cell neurons:neuron tissues:tissue proteins:protein infiltrates:infiltrate calcifications:calcification hormones:hormone clots:clot strokes:stroke tumours:tumour toes:toe elbows:elbow pills:pill vaccines:vaccine surgeries:surgery scans:scan swabs:swab investigations:investigation prescriptions:prescription diagnoses:diagnosis".split()
    ]
}
INFLECTIONS.update({"coughed": "cough", "stools": "stool", "prescribed": "prescribe"})
BOUNDARY_RULES = {
    r"\bx[\s-]*ray\b": "xray",
    r"\bmid[\s-]*(?:oesophagus|esophagus)\b": "midesophagus",
    r"\bpost[\s-]+operative\b": "postoperative",
    r"\bintra[\s-]+operatively\b": "intraoperatively",
    r"\bmyelo[\s-]+fibrosis\b": "myelofibrosis",
}
SPELLING.update(
    {
        "diarrhea": "diarrhoea",
        "thyroxin": "thyroxine",
        "beclometasone": "beclomethasone",
        "titers": "titres",
        "titer": "titre",
        "glycemia": "glycaemia",
    }
)
INFLECTIONS["titres"] = "titre"
BOUNDARY_RULES.update(
    {r"\bpost[\s-]*traumatic\b": "post traumatic", r"\bperi[\s-]*hilar\b": "perihilar"}
)
# Exact-letter boundary equivalences from the fixed reference vocabulary.
# No phonetic substitutions (e.g. "by basilar" is not "bibasilar").
COMPOUND_PREFIXES = (
    "non",
    "over",
    "under",
    "mid",
    "intra",
    "infra",
    "peri",
    "post",
    "pre",
    "sub",
    "bi",
    "anti",
    "neuro",
    "hyper",
    "hypo",
    "micro",
    "radio",
    "cardio",
    "broncho",
    "gastro",
)
COMPOUNDS = {}
for _term in sorted(previous.clinical_vocabulary()):
    _term = _term.casefold()
    if (
        not re.fullmatch("[a-z]{7,}", _term)
        or _term in DRUGS | PENDING_PRODUCTS | BLOCK
    ):
        continue
    for _prefix in COMPOUND_PREFIXES:
        if _term.startswith(_prefix) and len(_term) - len(_prefix) >= 4:
            COMPOUNDS[_prefix + " " + _term[len(_prefix) :]] = _term
COMPOUNDS.update({"check up": "checkup", "check ups": "checkup", "checkups": "checkup"})
SPELLING.update({"estrogen": "oestrogen", "estrogens": "oestrogens"})
INFLECTIONS["oestrogens"] = "oestrogen"
ANATOMICAL_RIGHT_FOLLOWERS = set(CONTEXT["right"].split()) | set(
    "side sided upper lower middle breast shoulder elbow ankle lobe lobes hemisphere atrium atrial ventricle ventricular coronary iliac renal pulmonary rib ribs finger fingers toe toes arm arms hand hands leg legs foot feet eye eyes ear ears kidney kidneys wrist wrists knee knees lung lungs".split()
)


def discourse_right(words, position):
    if position == 0 or words[position] != "right" or words[position - 1] != "all":
        return False
    tail = words[position + 1 : position + 4]
    if tail and tail[0] in ANATOMICAL_RIGHT_FOLLOWERS:
        return False
    if (
        len(tail) >= 3
        and tail[:2] == ["and", "left"]
        and tail[2] in ANATOMICAL_RIGHT_FOLLOWERS
    ):
        return False
    return True


CONTENT_STOP = {
    "a",
    "an",
    "and",
    "or",
    "of",
    "the",
    "to",
    "with",
    "without",
    "in",
    "on",
    "by",
    "for",
    "per",
    "from",
    "at",
    "is",
    "has",
    "have",
    "s",
}
EXTRA_MEDICAL = """pruritus|sjogren's syndrome|pacemaker|icu|calcification|check-up|cardiomyopathy|thorax|fibrosis|carotid artery|diabetes mellitus|pulmonary oedema|phalanx|vertigo|oedema|oesophagus|vertebra|splenomegaly|cyst|sternum|ent|ulna|abdominal x-ray|anastomosis|hyperglycaemia|paracentesis|prosthesis|dysplasia|measles|sarcoidosis|tenderness|crackles|clubbing|pathology|metastasis|stenosis|appendicitis|spasticity|hepatitis c|hernia|urology|prostate|iud|patella|myeloma|rheumatology|jaundice|shingles|dysphagia|pancreatitis|hyperplasia|chemotherapy|cirrhosis|oncology|rigidity|spirometry|lethargy|ekg|atrial fibrillation|sutures|trachea|fistula|aortic aneurysm|cytology|lymph node|cachexia|coeliac disease|paresis|anorexia|aneurysm|sarcoma|glaucoma|cataract|aortic valve|osteomyelitis""".split(
    "|"
)


@lru_cache(maxsize=8192)
def tokens(text):
    # Numeric ITN is inappropriate for names: "Stugeron plus 20" must not
    # become "Stugeron +20". This tokenizer never rewrites numeric meaning.
    text = re.sub(r"(?<=\w)['’](?=\w)", "", text.casefold())
    for pattern, canonical in BOUNDARY_RULES.items():
        text = re.sub(pattern, canonical, text)
    for split, joined in sorted(
        COMPOUNDS.items(), key=lambda pair: (-len(pair[0]), pair[0])
    ):
        text = re.sub(r"\b" + r"[\s-]+".join(split.split()) + r"\b", joined, text)
    text = re.sub(r"\b(?:hb\s*a\s*1\s*c|a\s*1\s*c)\b", "hbaonec", text)
    for acronym in [
        "ct",
        "mri",
        "ecg",
        "ekg",
        "tsh",
        "ldl",
        "hdl",
        "wbc",
        "mcv",
        "crp",
        "hiv",
        "pcr",
        "inr",
        "iud",
        "uti",
        "sle",
        "tia",
        "ssri",
        "rna",
    ]:
        text = re.sub(r"\b" + r"[\s.\-]*".join(acronym) + r"\b", acronym, text)
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)
    words = previous.canonicalize_medical_tokens(words, "hypothesis")
    return [INFLECTIONS.get(SPELLING.get(x, x), SPELLING.get(x, x)) for x in words]


def key(term):
    return tuple(tokens(term))


@lru_cache(maxsize=1)
def vocab():
    values = (
        {t.casefold() for t in previous.clinical_vocabulary()}
        | set(EXTRA_MEDICAL)
        | REVIEWED_DRUGS
        | {"dermal nevus", "dermal naevus"}
        | set(CONTEXT)
    )
    values -= BLOCK | PENDING_PRODUCTS | {"halls", "cranberry juice"}
    return sorted(values)


REVIEWED_DRUGS = DRUGS | set(
    json.loads(Path(__file__).with_name("reviewed_drugs.json").read_text())
)


@lru_cache(maxsize=4)
def patterns(kind):
    values = (
        vocab()
        if kind == "medical"
        else {
            "drug": sorted(DRUGS),
            "reviewed_drug": sorted(REVIEWED_DRUGS),
            "pending": sorted(PENDING_PRODUCTS),
        }[kind]
    )
    table = {}
    for t in values:
        k = key(t)
        if kind == "medical":
            k = tuple(w for w in k if w not in CONTENT_STOP)
        if k:
            table.setdefault(k, []).append(t)
    return table


@lru_cache(maxsize=4)
def trie(kind):
    root = {}
    for k, terms in patterns(kind).items():
        node = root
        for w in k:
            node = node.setdefault(w, {})
        node["_terms"] = terms
    return root


def find(words, kind):
    tree = trie(kind)
    source = [
        (i, w)
        for i, w in enumerate(words)
        if kind != "medical" or w not in CONTENT_STOP
    ]
    for i in range(len(source)):
        at = tree
        for j in range(i, len(source)):
            if source[j][1] not in at:
                break
            at = at[source[j][1]]
            if "_terms" in at:
                yield source[i][0], source[j][0] + 1, at["_terms"]


@lru_cache(maxsize=100000)
def mentions(text, kind="medical", reference=False, scope_context=True):
    words = tokens(text)
    blocked = set()
    hits = []
    for i, end, terms in find(words, "pending"):
        blocked.update(range(i, end))
    if kind == "pending":
        blocked = set()
    if kind != "medical":
        by = {}
        for i, end, terms in find(words, kind):
            if blocked.intersection(range(i, end)):
                continue
            if i not in by or end > by[i]:
                by[i] = end
        stop = 0
        for i, end in sorted(by.items()):
            if i < stop:
                continue
            hits.append({"key": " ".join(words[i:end]), "position": i})
            stop = end
        return words, hits
    marked = set()
    for i, end, terms in find(words, kind):
        if blocked.intersection(range(i, end)):
            continue
        if end - i == 1 and discourse_right(words, i):
            continue
        term = terms[0]
        context = set(words[max(0, i - 8) : end + 8])
        if (
            scope_context
            and end - i == 1
            and term in CONTEXT
            and not (context & {SPELLING.get(x, x) for x in CONTEXT[term].split()})
        ):
            continue
        if scope_context and end - i == 1 and term in DENY and context & DENY[term]:
            continue
        marked.update(j for j in range(i, end) if words[j] not in CONTENT_STOP)
    return words, [
        {
            "key": words[i],
            "position": i,
            "context": " ".join(words[max(0, i - 6) : i + 7]),
        }
        for i in sorted(marked)
    ]


def uncertain_name_positions(reference, hypothesis, drug_kind):
    rw, pending = mentions(reference, "pending", True)
    if not pending:
        return set()
    if (
        not re.search(r"\b(?:tablet|capsule|inhaler|medicine|dose)\b", reference, re.I)
        and not previous.extract(reference)["facts"]
    ):
        return set()
    _, known = mentions(reference, drug_kind, True)
    hw, candidates = mentions(hypothesis, drug_kind)
    projection = previous.context_matcher.projection(rw, hw)
    excluded = set()
    for slot in pending:
        at = projection(slot["position"])
        near = sorted(candidates, key=lambda x: abs(x["position"] - at))
        if not near or abs(near[0]["position"] - at) > 2:
            continue
        candidate = near[0]
        distance = abs(candidate["position"] - at)
        if any(
            abs(projection(x["position"]) - candidate["position"]) <= distance
            for x in known
        ):
            continue
        excluded.update(
            range(
                candidate["position"],
                candidate["position"] + len(candidate["key"].split()),
            )
        )
    return excluded


def uncertain_clinical_positions(reference, hypothesis, kind):
    """Abstain locally at unverified clinical source labels, never whole rows."""
    rw = tokens(reference)
    slots = [i for i, w in enumerate(rw) if w in PENDING_SOURCE_LABELS]
    if not slots:
        return set()
    _, known = mentions(reference, kind, True)
    hw, candidates = mentions(hypothesis, kind)
    projection = previous.context_matcher.projection(rw, hw)
    held = set()
    for position in slots:
        at = projection(position)
        near = sorted(candidates, key=lambda x: abs(x["position"] - at))
        if not near or abs(near[0]["position"] - at) > 2:
            continue
        candidate = near[0]
        distance = abs(candidate["position"] - at)
        if any(
            abs(projection(x["position"]) - candidate["position"]) <= distance
            for x in known
        ):
            continue
        held.update(
            range(
                candidate["position"],
                candidate["position"] + len(candidate["key"].split()),
            )
        )
    return held


def medical_paths(rw, hw, r, h, scoped_positions, held):
    """Two local ordered paths, with a provider-blind conservative selection.

    Exact full-word matches let a reference phrase retain unchanged components
    even if one component prevents dictionary extraction in the hypothesis.
    Forced matches partition the remaining mentions, preventing crossing or
    reusing an occurrence. Both paths keep the original 32-token context bound.
    """
    excluded = {w for k in patterns("medical") for w in k}
    expected = previous.context_matcher.projection(rw, hw, excluded)

    def eligible(operations):
        return [
            o
            for o in operations
            if o["type"] != "extra" or o["hypothesis"]["position"] in scoped_positions
        ]

    local = eligible(previous.context_matcher.align(r, h, expected))
    equality = {}
    chunks = jiwer.process_words(" ".join(rw), " ".join(hw)).alignments[0] if rw else []
    for chunk in chunks:
        if chunk.type == "equal":
            for n in range(chunk.ref_end_idx - chunk.ref_start_idx):
                equality[chunk.ref_start_idx + n] = chunk.hyp_start_idx + n
    anchors = []
    for index, mention in enumerate(r):
        hp = equality.get(mention["position"])
        if (
            hp is not None
            and hp not in held
            and abs(expected(mention["position"]) - hp)
            <= previous.context_matcher.WINDOW
        ):
            anchors.append((index, hp))
    anchored = []
    ri = hi = 0
    positions = [x["position"] for x in h]
    for index, hp in anchors:
        before = bisect_left(positions, hp)
        anchored.extend(
            previous.context_matcher.align(r[ri:index], h[hi:before], expected)
        )
        mention = {
            "key": hw[hp],
            "position": hp,
            "context": " ".join(hw[max(0, hp - 6) : hp + 7]),
        }
        anchored.append(
            {"type": "correct", "reference": r[index], "hypothesis": mention}
        )
        ri = index + 1
        hi = bisect_right(positions, hp)
    anchored.extend(previous.context_matcher.align(r[ri:], h[hi:], expected))
    anchored = eligible(anchored)
    paths = {"extractor_local": local, "word_anchors": anchored}
    stats = {name: previous.context_matcher.counts(ops) for name, ops in paths.items()}
    # These are alternative admissible lexical alignments, not alternative
    # references. Prefer fewer unsupported error claims, then fewer additions;
    # an exact tie prefers the path supported by the full-word anchors.
    chosen = min(
        paths,
        key=lambda name: (
            stats[name]["reference_errors"],
            stats[name]["errors"],
            name != "word_anchors",
        ),
    )
    return paths[chosen], chosen, stats


def score(reference, hypothesis, kind="medical", reference_mentions=None):
    rw, r = reference_mentions if reference_mentions is not None else mentions(reference, kind, True)
    hw, h = mentions(hypothesis, kind)
    held = (
        uncertain_name_positions(
            reference,
            hypothesis,
            "reviewed_drug" if kind == "reviewed_drug" else "drug",
        )
        if kind != "pending"
        else set()
    )
    partial_held = (
        uncertain_clinical_positions(reference, hypothesis, kind)
        if kind != "pending"
        else set()
    )
    unscored_count = sum(x["position"] in partial_held for x in h)
    held |= partial_held
    h = [x for x in h if x["position"] not in held]
    if kind == "medical":
        scoped_positions = {x["position"] for x in h}
        hw, h = mentions(hypothesis, kind, False, False)
        h = [x for x in h if x["position"] not in held]
        ops, path, alternatives = medical_paths(rw, hw, r, h, scoped_positions, held)
        return {
            **previous.context_matcher.counts(ops),
            "operations": ops,
            "unscored_extra_candidates": unscored_count,
            "alignment_path": path,
            "alignment_candidates": alternatives,
        }
    a, b = Counter(x["key"] for x in r), Counter(x["key"] for x in h)
    excluded = {w for k in patterns(kind) for w in k}
    expected = previous.context_matcher.projection(rw, hw, excluded)
    operations = previous.context_matcher.align(r, h, expected)
    return {
        "unscored_extra_candidates": unscored_count,
        "reference": sum(a.values()),
        "correct": sum((a & b).values()),
        "missing": sum((a - b).values()),
        "extra": sum((b - a).values()),
        "missing_terms": dict(a - b),
        "extra_terms": dict(b - a),
        "sequence": previous.context_matcher.counts(operations),
        "operations": operations,
    }


def short_unit_in_medication_clause(text, unit_start):
    prefix = text[max(0, unit_start - 90):unit_start]
    if not re.search(r"\d\s*$", prefix):
        return False
    clause = re.split(r"[;!?\n]|\.(?!\d)", prefix)[-1]
    words, drugs = mentions(clause, "reviewed_drug")
    if not drugs:
        return False
    last = drugs[-1]
    tail = words[last["position"] + len(last["key"].split()):]
    # Refuse unrelated phrases even when a medication appeared earlier.
    allowed = {"at", "a", "dose", "of", "give", "take", "to", "inject"}
    return bool(tail and all(x in allowed or re.fullmatch(r"\d+(?:\.\d+)?", x) for x in tail))
