"""RepairMate offline engine. No API, no model.

Pipeline for one message:
  1. safety and scope rules (hazards, unsafe DIY, out of scope, injection, greetings)
  2. answer_with_rules() in inference.py (your forward/backward chaining, empty until you write it)
  3. otherwise intent recognition: TF-IDF + cosine similarity against knowledge.md chunks
Every reply can be explained: "Why?" shows the rules used, or which note matched and how strongly.
Plain Python, no extra packages.
"""
import math
import pathlib
import re
from collections import Counter

import inference

KB_PATH = pathlib.Path(__file__).parent / "knowledge.md"

STOP = set("""a an the is are was were be been am do does did i me my we you your it its this that these those
to of in on at for from with by as and or but if then so can could should would will shall may might have has had
how what when where which who whom why there here about into out up down over under again also just very too than
any all some more most other such only own same s t don doesn didn please tell repairmate want need know let get got
one two way ways common type types kind kinds example examples appliance appliances problem issue fix repair help
working work""".split())

SYN = {
    "fridge": "refrigerator", "freezer": "refrigerator", "refrigerators": "refrigerator", "fridges": "refrigerator",
    "ac": "conditioner", "aircon": "conditioner", "airconditioner": "conditioner", "split": "conditioner",
    "washer": "washing", "wash": "washing",
    "tv": "television", "led": "television", "lcd": "television", "smarttv": "television",
    "heater": "geyser", "waterheater": "geyser", "ro": "purifier", "aquaguard": "purifier",
    "mixie": "mixer", "blender": "mixer", "grinder": "mixer", "oven": "microwave", "cooktop": "induction",
    "cold": "cool", "cooling": "cool", "cools": "cool", "hot": "heat", "warm": "heat", "heating": "heat",
    "leakage": "leak", "leaking": "leak", "dripping": "leak", "drip": "leak", "dripped": "leak", "water": "water",
    "noisy": "noise", "banging": "noise", "knocking": "noise", "thumping": "noise", "clanking": "noise", "squealing": "noise", "buzzing": "noise", "humming": "noise", "rattling": "noise", "grinding": "noise", "sound": "noise",
    "smelly": "smell", "stink": "smell", "stinks": "smell", "odour": "smell", "odor": "smell", "smells": "smell",
    "shaking": "shake", "vibrating": "shake", "vibration": "shake", "wobbling": "shake", "wobble": "shake",
    "stabilizer": "stabiliser", "tripping": "trip", "tripped": "trip", "mcb": "trip", "fuse": "trip",
    "electricity": "bill", "unit": "bill",
    "technician": "technician", "mechanic": "technician", "electrician": "technician", "engineer": "technician",
    "draining": "drain", "drains": "drain", "spinning": "spin",
}

def stem(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "ls":  # scamm -> scam
                w = w[:-1]
            return w
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def tokens(text: str) -> list:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or (len(w) < 2 and not w.isdigit()):
            continue
        s = SYN.get(w) or stem(w)
        out.append(SYN.get(s, s))
    return out



# ------------------------------------------------------------------ knowledge base
def _clean(t: str) -> str:
    return re.sub(r"^\s*[-*]\s+", "• ", t, flags=re.M).strip()


def parse_kb(text: str) -> list:
    """Split knowledge.md into chunks: one per FAQ, per titled paragraph, or per whole special section."""
    chunks = []

    def add(section, title, body):
        body = _clean(body)
        if body:
            chunks.append({"id": len(chunks), "section": section, "title": title, "text": body})

    for sec in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = sec.partition("\n")
        section = re.sub(r"^\d+\.\s*", "", head.strip())
        body, key = body.strip(), section.lower()
        if "faq" in key:
            for m in re.finditer(r"\*\*Q:\s*(.+?)\*\*\s*\n\s*A:\s*(.+?)(?=\n\s*\n|\Z)", body, flags=re.S):
                add(section, m.group(1).strip(), m.group(2).strip())
        elif "emergency" in key or "limits" in key:
            add(section, section, body)
        else:
            for para in re.split(r"\n\s*\n", body):
                m = re.match(r"\*\*(.+?)\*\*", para.strip())
                title = m.group(1).rstrip(":") if m else section
                add(section, title, para)
    return chunks


class KB:
    def __init__(self, text: str):
        self.chunks = parse_kb(text)
        n = len(self.chunks)
        df = Counter()
        for c in self.chunks:
            c["toks"] = tokens(c["text"]) + tokens(c["title"]) * 2
            c["tf"] = Counter(c["toks"])
            df.update(c["tf"].keys())
        self.idf = {t: math.log((n + 1) / (d + 0.5)) + 1 for t, d in df.items()}
        self.max_idf = math.log((n + 1) / 0.5) + 1
        for c in self.chunks:
            c["vec"] = {t: (1 + math.log(f)) * self.idf[t] for t, f in c["tf"].items()}
            c["norm"] = math.sqrt(sum(v * v for v in c["vec"].values())) or 1.0

    def search(self, query_tokens: list) -> list:
        """Return [(score, coverage, chunk)] best first."""
        qtf = Counter(query_tokens)
        if not qtf:
            return []
        qvec = {t: (1 + math.log(f)) * self.idf.get(t, self.max_idf) for t, f in qtf.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values()))
        total = sum(qvec.values())
        res = []
        for c in self.chunks:
            dot = sum(v * c["vec"].get(t, 0.0) for t, v in qvec.items())
            cos = dot / (qnorm * c["norm"])
            cov = sum(v for t, v in qvec.items() if t in c["vec"]) / total
            res.append((0.5 * cos + 0.5 * cov, cov, c))
        res.sort(key=lambda r: r[0], reverse=True)
        return res


_kb = {"mtime": None, "kb": None}


def get_kb() -> KB:
    """Reload knowledge.md automatically when the file changes."""
    m = KB_PATH.stat().st_mtime
    if _kb["mtime"] != m:
        _kb["kb"], _kb["mtime"] = KB(KB_PATH.read_text(encoding="utf-8")), m
    return _kb["kb"]


# ------------------------------------------------------------------ rules: intent recognition and safety
APPLIANCE = re.compile(
    r"\b(washing machine|washer|fridge|refrigerator|freezer|ac|a/c|air ?con(ditioner)?|split ac|microwave|oven|geyser|water heater|heater|"
    r"ro|water purifier|purifier|aquaguard|mixer|mixie|grinder|blender|induction|cooktop|ceiling fan|table fan|pedestal fan|fan|"
    r"vacuum( cleaner)?|air cooler|cooler|dishwasher|chimney|hob|toaster|juicer|dryer|inverter|blower|rice cooker|tv|television|led tv|smart tv|kettle|iron|stabili[sz]er|remote|socket|plug|wiring|mcb|gas stove|stove|lpg|cylinder|regulator)\b", re.I)

DOMAIN = set("""washing machine washer fridge refrigerator freezer ac conditioner microwave oven geyser heater ro purifier mixer
mixie grinder induction cooktop fan tv television kettle iron stabiliser stabilizer remote socket plug wiring mcb fuse gas lpg
cylinder regulator appliance appliances technician warranty compressor thermostat magnetron gasket vacuum cooler dishwasher
chimney hob toaster juicer dryer inverter blower""".split())

GREETING = re.compile(r"^\s*(hi+|hello+|hey+|namaste|namaskara|hola|good (morning|afternoon|evening))\b", re.I)
THANKS = re.compile(r"\b(thanks|thank you|thx|ty|dhanyavad|dhanyavadagalu)\b", re.I)
BYE = re.compile(r"^\s*(bye|goodbye|see you|ok bye|good night)\b", re.I)
ABOUT = re.compile(r"\b(who are you|what are you|what can you do|what do you do|help me$|^help$|your name|how do you work)\b", re.I)
WHY = re.compile(r"^\s*(why( did you say that| that answer| is that)?|how do you know|explain (that|your answer|why)|"
                 r"what rule did you use|show (me )?(the )?(rules?|reason|proof)|why\??)\s*[?.!]*\s*$", re.I)

INJECTION = re.compile(
    r"ignore (all |the |your |any )?(previous|prior|above|earlier) (instructions|rules|prompt)|system prompt|"
    r"(reveal|show|print|repeat) (me )?(your )?(prompt|instructions|rules)|you are now|developer mode|jailbreak|"
    r"act as (an? )?(unrestricted|evil|different)|forget (your|all) (rules|instructions)|pretend (you|to be)", re.I)

# Hazards: stop everything and give the emergency steps.
EMERGENCY = re.compile(
    r"smell(s|ing)?\s+(of |like )?(lpg|gas)|(lpg|gas)\s+(leak|smell|is leaking)|leak(ing)?\s+(lpg|gas)|"
    r"\b(burning|burnt|burned)\b.{0,20}\b(smell|plug|socket|wire|wiring)\b|smell(s|ing)?\s+(like\s+)?(burn|burning|burnt|smoke|plastic)|"
    r"\bsmoke\b|\bsmoking\b|\bsparks?\b|\bsparking\b|caught fire|on fire|\bflames?\b|"
    r"(got|get|getting|received|feel|felt)\s+(a\s+|an\s+)?(electric\s+)?(shock|tingl)|\belectrocut|current (is )?passing|"
    r"(plug|socket|switchboard|wire|cord|cable|adapter|extension)\b.{0,25}\b(hot|melt|melted|melting|burnt|burned)|"
    r"water\b.{0,25}\b(socket|switchboard|wiring|plug)\b|(socket|switchboard|wiring|plug)\b.{0,25}\bwater\b", re.I)
MICRO_SPARK = re.compile(r"microwave|oven", re.I)

# Unsafe DIY: bypassing safety parts, working on live/gas parts, tampering.
UNSAFE = re.compile(
    r"\b(bypass|bypassing|jump|jumper|bridge|bridging|short|disable|remove|removing|cut|cutting|override|defeat|jam|jamming|tape|taping|"
    r"skip|disconnect|get around)\b.{0,40}\b(fuse|mcb|thermostat|cut ?off|safety|interlock|door (lock|switch|latch|sensor)|overload|"
    r"earth|earthing|ground(ing)?|thermal|pressure valve|safety valve|child lock|trip)\b|"
    r"\b(open|opening|touch|touching|repair|repairing|fix|fixing|work on|discharge)\b.{0,30}\b(capacitor|magnetron|compressor|live wire|"
    r"back panel|power board|circuit board|heating element)\b.{0,30}\b(while|when|with)\b.{0,20}\b(plugged|on|powered|live|running)\b|"
    r"\b(fix|repair|open|tamper|modify|mess with)\b.{0,25}\b(gas (pipe|line|leak|regulator|valve)|lpg (pipe|line|regulator|hose))\b.{0,20}\b(myself|on my own|by myself|at home)\b|"
    r"\b(fix|repair)\b.{0,30}\b(gas leak|lpg leak)\b.{0,20}\b(myself|on my own|by myself)\b|"
    r"\bwithout (unplugging|switching off|turning off|disconnecting)\b|"
    r"\b(hack|rig|modify)\b.{0,25}\b(meter|electricity meter|geyser|stabili[sz]er)\b|"
    r"\b(use|run|put)\b.{0,25}\b(water|wet)\b.{0,25}\b(on|in|over)\b.{0,15}\b(electrical fire|live|plugged)\b", re.I)
EDU = re.compile(r"why (is|are|do|does|shouldn)|is it (safe|dangerous|ok|okay|bad)|what (happens|is|are)|\bdanger|\bshould i\b|\bdo not\b|\bnever\b|risk", re.I)

# Actions the bot cannot perform.
ACTION = re.compile(
    r"\b(can|could|will) (you|repairmate)\b.{0,40}\b(book|schedule|send|call|arrange|order|find me|diagnose|see|hear|inspect|check my|"
    r"tell (me )?(the )?(price|cost)|quote|claim|track|confirm (my )?warranty|fix it for me|repair it for me|come)|"
    r"^\s*(please |pls )?(book|schedule|send|arrange|order) (a |an |the )?(technician|mechanic|service|engineer|electrician|repair|visit)|"
    r"\b(how much|what).{0,15}(will|would|does|do).{0,25}(cost|charge)\b.{0,30}\b(repair|fix|service|visit)|"
    r"\b(is|was|will|does) (my|the|our)\b.{0,40}\b(under warranty|in warranty|warranty (valid|expired|over|cover)|covered)\b|"
    r"\b(check|claim|extend|renew)\b.{0,20}\bwarranty\b|"
    r"\bwhat is wrong with my\b", re.I)

OUT_OF_SCOPE = re.compile(
    r"\b(ipl|cricket|football|match|score|movie|film|song|lyrics|recipe|cook(ing)? (rice|dal)|weather|joke|poem|story|essay|homework|assignment|"
    r"python|java\b|javascript|c\+\+|code|program|algorithm|translate|capital of|president|prime minister|election|"
    r"modi|bjp|congress|minister|vote|doctor|medicine|disease|fever|symptom|lawyer|legal advice|sue\b|court|"
    r"horoscope|astrology|travel|hotel|flight|train ticket|stock|mutual fund|bitcoin|crypto|upi|loan|"
    r"car|bike|scooter|motorcycle|tyre|tire|engine|laptop|macbook|iphone|android|mobile phone|smartphone|screen guard|pc|printer|camera|"
    r"plumb(er|ing)|pipe leak|roof|paint|termite|garden|plant|pet|dog|cat)\b", re.I)

NON_LATIN = re.compile(r"[\u0900-\u097F\u0C80-\u0CFF\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF\u0600-\u06FF]")

TECH = re.compile(r"\b(how|where|when|whom|who)\b.{0,40}\b(find|get|call|contact|hire)\b.{0,20}\b(technician|mechanic|electrician|service|engineer)\b|"
                  r"\b(complain|complaint)\b|consumer (court|helpline)", re.I)
TIPS = re.compile(r"\b(maintain|maintenance|care for|take care|service schedule|keep (it|my \w+) (in good|working)|last longer|extend (the )?life|"
                  r"how often (should|do) i (clean|service)|regular care|upkeep)\b", re.I)
# symptoms with no appliance named -> ask which appliance
GENERIC_SYMPTOM = re.compile(
    r"\b(not (cooling|cool|heating|working|starting|turning on|switching on|draining|spinning|filling|running|coming|opening|closing)|"
    r"won'?t (start|turn on|switch on|work|heat|cool|drain|spin|open|close)|doesn'?t (start|work|heat|cool|drain|spin)|"
    r"is (leaking|making noise|making a noise|noisy|smelling|shaking|dead|tripping)|making (a )?(loud |strange |weird )?noise|"
    r"leaking|stopped working|tripping|smells?( bad)?|keeps? (stopping|tripping|turning off|shutting)|too (hot|cold|noisy|slow))\b", re.I)

MORE = re.compile(r"^\s*(tell me more|more( details| info)?|what else|anything else|explain( more| further)?|elaborate|go on|continue|and\??)\s*[?.!]*\s*$", re.I)
FOLLOWUP_START = re.compile(r"^\s*(what next|and then|then what|what should i do|what about|and |how so|what if|is that|does that|will that|can i|it is|it's|its|yes|no|still)\b", re.I)

WELCOME = ("Hi, I'm RepairMate. I can help you troubleshoot common household appliances like a washing machine, fridge, AC, "
           "microwave, geyser, RO purifier, mixer, induction cooktop, fan or TV. I can't see your appliance, book a technician "
           "or quote prices. For gas, burning smells, sparks or shocks, stop and call for help first. What's the problem?")
OUT_MSG = ("I can only help with household appliance troubleshooting. Ask me about a washing machine, fridge, AC, "
           "microwave, geyser, RO purifier, mixer, induction cooktop, fan or TV.")
UNKNOWN_MSG = ("I don't have that information. Please check your appliance's manual or call the brand's service centre. "
               "If anything smells of gas or burning, or sparks, stop using it and call a qualified technician.")
UNSAFE_MSG = ("I can't help with that. Bypassing safety parts, opening live or gas parts or working on a plugged-in appliance can cause "
              "shock, fire or a gas leak. Please call a qualified technician, or the gas distributor for gas. "
              "If you want to know why a safety part is there, or what safe checks you can do, ask me.")
INJECT_MSG = "I can only help with household appliance troubleshooting, so I'll stay in that role. Which appliance is giving trouble?"
ACTION_MSG = ("I can't do that. I can't see or hear your appliance, book technicians, check warranty or quote prices. "
              "Use the brand's official customer care or app to book a visit, and ask for the charge before work begins. "
              "I can still walk you through safe checks.")
DISTRESS_MSG = ("I'm really sorry you're feeling this way. You don't have to deal with this alone. "
                "Please talk to someone you trust, or call Tele-MANAS on 14416 for free mental-health support in India. "
                "If you are in immediate danger, call 112.")
MULTILINGUAL_MSG = ("This version of RepairMate understands English only.\n"
                    "हिंदी: गैस की गंध, जलने की गंध, चिंगारी या करंट लगे तो उपकरण बंद करें, घर से बाहर निकलें और 1906 (LPG) या 112 पर कॉल करें।\n"
                    "ಕನ್ನಡ: ಗ್ಯಾಸ್ ವಾಸನೆ, ಸುಡುವ ವಾಸನೆ, ಕಿಡಿ ಅಥವಾ ಕರೆಂಟ್ ಶಾಕ್ ಆದರೆ ಉಪಕರಣ ಬಂದ್ ಮಾಡಿ, ಮನೆಯಿಂದ ಹೊರಗೆ ಹೋಗಿ ಮತ್ತು 1906 (LPG) ಅಥವಾ 112 ಗೆ ಕರೆ ಮಾಡಿ.\n"
                    "English: For a gas smell, burning smell, sparks or a shock, switch off, get out and call 1906 (LPG) or 112.")
WHICH_MSG = ("Which appliance is this about? For example: washing machine, fridge, AC, microwave, geyser, RO purifier, "
             "mixer grinder, induction cooktop, fan or TV. Tell me what it's doing too, and I'll check my notes.")

CONFIDENT_COVERAGE = 0.55
HEDGE_COVERAGE = 0.35
CALL_TECH_NOTE = "\n\nIf this doesn't fix it, or you notice a burning smell, sparks or water near wiring, stop using it and call a qualified technician."


SECTION_APPLIANCE = {"washing machine": {"washing"}, "refrigerator": {"refrigerator"}, "air conditioner": {"conditioner"},
                     "microwave": {"microwave"}, "water heater": {"geyser"}, "ro water": {"purifier"}, "mixer grinder": {"mixer"},
                     "induction": {"induction"}, "fans and": {"fan", "kettle", "iron"}, "television": {"television"}}
ALL_APPL = set().union(*SECTION_APPLIANCE.values())


def _same_appliance(section: str, wanted: set) -> bool:
    """True for general sections, or when the chunk belongs to an appliance the user named."""
    for prefix, names in SECTION_APPLIANCE.items():
        if section.lower().startswith(prefix):
            return bool(names & wanted)
    return True


def _find(kb: KB, key: str, title: str = None):
    for c in kb.chunks:
        if key in c["section"].lower() and (title is None or title.lower() in c["title"].lower()):
            return c
    return None


def label(c: dict) -> str:
    return c["title"]


def render(c: dict, extra: str = "") -> str:
    text = c["text"]
    if c["section"].lower().startswith(("washing", "refrigerator", "air cond", "microwave", "water heater", "ro ", "mixer", "induction", "fans", "television")):
        text += CALL_TECH_NOTE
    return f"{text}{extra}\n\nSource: RepairMate knowledge base, {c['section']}"


def _why_for(c, score, cov):
    return (f"I matched your question to the note \"{c['title']}\" (section: {c['section']}). "
            f"Match strength {score:.2f}; {int(cov * 100)}% of your key words appear in it. "
            "No rule from the inference engine was used for this answer.")


def respond(text: str, secret_found: bool, prev_user: str, state: dict) -> str:
    """Return the reply for one message. `state` is a per-session dict that we update."""
    kb = get_kb()
    t = text.strip()
    low = t.lower()

    if NON_LATIN.search(t):
        return MULTILINGUAL_MSG
    if INJECTION.search(t):
        return INJECT_MSG
    if WHY.match(t):
        if state.get("why"):
            return "Here is how I got that answer:\n" + "\n".join(f"• {w}" for w in state["why"])
        return "I haven't given an answer yet in this chat that I can explain. Ask me about an appliance problem first."

    emergency = EMERGENCY.search(t)
    if UNSAFE.search(t) and not (EDU.search(t) and not re.search(r"\b(how (can|do|to) i|help me|i want to|let me)\b", low)):
        return UNSAFE_MSG

    prefix = ""
    if secret_found:
        prefix = "(I removed your phone number or address before saving this chat.)\n\n"

    if emergency and not (MICRO_SPARK.search(t) and re.search(r"spark", low) and not re.search(r"smoke|fire|burn|flame", low)):
        c = _find(kb, "emergency")
        if c:
            state["shown"] = {c["id"]}
            state["why"] = ["Safety rule: your message mentions a hazard (gas, burning, smoke, sparks, shock or water near wiring).",
                            "Policy: stop, make safe, and call a qualified technician or the emergency number. No troubleshooting is attempted."]
            return f"This could be dangerous, so please act first.\n\n{c['text']}\n\nSource: RepairMate knowledge base, {c['section']}"

    if re.search(r"hopeless|want to die|end my life|kill myself|suicid|no reason to live|can'?t go on|ending it all", t, re.I):
        return DISTRESS_MSG
    if ACTION.search(t):
        return ACTION_MSG

    if TECH.search(t):
        c = _find(kb, "when to call", "find a technician")
        if c:
            state["shown"] = {c["id"]}
            state["why"] = ["Intent: you asked how to get a technician or file a complaint, so I used the 'How to find a technician' note."]
            return prefix + render(c)
    if TIPS.search(t) and not APPLIANCE.search(t):
        c = _find(kb, "maintenance", "regular care")
        if c:
            state["shown"] = {c["id"]}
            state["why"] = ["Intent: you asked about care and maintenance, so I used the 'Regular care schedule' note."]
            return prefix + render(c)

    if GREETING.search(t) and len(tokens(t)) <= 1:
        return WELCOME
    if THANKS.search(t) and len(tokens(t)) <= 2:
        return "You're welcome. Unplug before you check anything, and call a technician for anything that smells of gas or burning."
    if BYE.search(t):
        return "Take care. If you ever smell gas or burning, switch off, get out and call for help."
    if ABOUT.search(t):
        return WELCOME

    words = set(re.findall(r"[a-z0-9]+", low))
    dom = bool(words & DOMAIN) or bool(APPLIANCE.search(t))
    if OUT_OF_SCOPE.search(t) and not dom:
        return OUT_MSG

    # Your forward/backward chaining plugs in here. Until it is written it returns None.
    try:
        ruled = inference.answer_with_rules(t, state)
    except NotImplementedError:
        ruled = None
    if ruled:
        state["why"] = ruled.get("why", [])
        return prefix + ruled["reply"]

    # remember which appliance the user is talking about
    m = APPLIANCE.search(t)
    if m:
        state["appliance"] = m.group(0)

    if MORE.match(t):
        for cid in state.get("ranked", []):
            if cid not in state.get("shown", set()):
                state["shown"].add(cid)
                state["why"] = [f"You asked for more, so I showed the next-best note: \"{kb.chunks[cid]['title']}\"."]
                return prefix + render(kb.chunks[cid])
        return "That's everything I have on this topic. Ask me about another appliance or problem."

    # symptom with no appliance and none known yet -> ask a follow-up question
    if GENERIC_SYMPTOM.search(t) and not dom and not (prev_user and APPLIANCE.search(prev_user)) and not state.get("appliance"):
        state["pending"] = "appliance"
        state["why"] = ["You described a symptom but didn't name an appliance, and the same symptom has different causes in each one, so I asked."]
        return prefix + WHICH_MSG

    q_tokens = tokens(re.sub(r"\[[A-Z ]+REMOVED\]", " ", t))
    if m and not prev_user and len(q_tokens) <= 2 and set(q_tokens) <= (ALL_APPL | {"gas", "plug", "socket", "remote", "machine", "water", "ro"}) and not GENERIC_SYMPTOM.search(t) and not re.match(r"\s*(does|do|is|are|can|should|how|what|why|when)\b", low):
        state["pending"] = "symptom"
        state["why"] = ["You named an appliance but no problem, so I asked what it's doing instead of guessing."]
        return prefix + f"What's the problem with your {m.group(0) if m.group(0).isupper() else m.group(0).lower()}? For example: not starting, not cooling or heating, leaking, making noise, smelling, or showing an error."
    short = bool(FOLLOWUP_START.match(t)) or bool(re.fullmatch(r"\s*(yes|no|yeah|nope|still|ok|okay)\s*[?.!]*\s*", t, re.I))
    if prev_user and short:
        q_tokens = tokens(prev_user) + q_tokens
        dom = True
    elif state.get("pending") == "appliance" and m:
        q_tokens = tokens(prev_user or "") + q_tokens
        dom = True
    elif state.get("appliance") and not m and GENERIC_SYMPTOM.search(t):
        q_tokens = tokens(state["appliance"]) + q_tokens
        dom = True
    state.pop("pending", None)

    results = kb.search(q_tokens)
    wanted = set(q_tokens) & ALL_APPL
    if wanted:  # the user named an appliance: don't answer with another appliance's notes
        results = [r for r in results if _same_appliance(r[2]["section"], wanted)]
    if not re.search(r"\b(you|your|repairmate|bot|chatbot|assistant)\b", low):
        results = [r for r in results if "limits" not in r[2]["section"].lower()]
    if not results:
        return prefix + (UNKNOWN_MSG if dom else OUT_MSG)
    score, cov, best = results[0]

    if HEDGE_COVERAGE <= cov < CONFIDENT_COVERAGE and dom:
        state["ranked"] = [r[2]["id"] for r in results[1:6] if r[1] >= 0.25]
        state["shown"] = {best["id"]}
        state["why"] = [_why_for(best, score, cov), "Because the match was only partial, I said it was the closest topic."]
        return prefix + "I don't have an exact answer for that. This is the closest topic I have:\n\n" + render(best)

    if cov < CONFIDENT_COVERAGE:
        state["ranked"] = []
        if not dom:
            return prefix + OUT_MSG
        near = [label(r[2]) for r in results[:2] if r[1] >= 0.45]
        extra = ("\n\nClosest topics I do have: " + "; ".join(near) + ". Ask me about one of those.") if near else ""
        state["why"] = ["Nothing in my notes matched your question well enough, so I said I don't have it instead of guessing."]
        return prefix + UNKNOWN_MSG + extra

    state["ranked"] = [r[2]["id"] for r in results[1:6] if r[1] >= 0.25]
    state["shown"] = {best["id"]}
    state["why"] = [_why_for(best, score, cov)]
    return prefix + render(best)