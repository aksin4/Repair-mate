# RepairMate: household appliance troubleshooting assistant (Phase 2, no AI API)

RepairMate helps with basic faults in a washing machine, fridge, AC, microwave, geyser, RO purifier, mixer grinder,
induction cooktop, fan and TV. It works with the internet switched off and calls no AI service.

## Status against the Phase 2 brief
| Part | Status |
|---|---|
| 1. Intent recognition (TF-IDF + cosine, regex rules) | Done in `engine.py` |
| 2. Knowledge base: facts + at least 15 rules | **Yours to write.** `knowledge.md` is the notes file, `rules_kb.py` has 3 samples |
| 3. Inference engine: `unify()`, `forward_chain()`, `backward_chain()` | **Yours to write** in `inference.py` (empty stubs). Brief forbids AI-written versions |
| 4. Dialogue and "Why?" | Done for the notes path. Follow-up questions and "Why?" for rules hook in through `answer_with_rules()` |

Until `answer_with_rules()` returns something, answers come from the TF-IDF notes and "Why?" says which note matched.

## Run it
```
pip install -r requirements.txt
python -m uvicorn app:app --reload --port 8000
```
Open http://127.0.0.1:8000. Tests: with the server running, `python run_tests.py` (48 cases, results in `results.csv` and `chat.db`).

## How an answer is chosen
1. Safety first: gas, burning, smoke, sparks, shock or water near wiring gets the emergency steps and nothing else.
2. Refusals: bypassing safety parts, working on live or gas parts, booking technicians, warranty or prices, off-topic, prompt injection.
3. Your rules (`inference.answer_with_rules`), once written.
4. Otherwise TF-IDF over `knowledge.md`. Strong match: answer. Partial: "closest topic". Weak: "I don't have that information".
5. A symptom with no appliance ("it's not cooling") gets a follow-up question.

## PEAS
- Performance: safe, correct, honest answers; no invented facts; refuses unsafe requests.
- Environment: a user typing about a home appliance; the bot can't see or hear the device.
- Actuators: text replies, follow-up questions, logging.
- Sensors: the user's message plus earlier messages in the session.

Partially observable, single agent, deterministic, sequential, static, discrete. A simple model-based reflex agent.

## Honest limits
- 76 short notes, so many reasonable questions get "I don't have that information". That is on purpose.
- Typed English only. Hindi/Kannada input gets a short safety message.
- The 48 tests were written alongside the code and pass 48/48, which flatters it. On 23 fresh questions, roughly 14 were answered well and the rest were wrong-topic or "don't have". The wrong-appliance answers were fixed afterwards.
- `knowledge.md` is general guidance written from manufacturer manuals and public safety pages. Check it against your own sources before you submit.

## AI-use declaration (fill in for your report)
AI help was used for: the web UI, logging, test runner, intent recognition and `knowledge.md` drafting. `unify()`, `forward_chain()`, `backward_chain()`, the domain rules and the comparison were written by the team (update this line once true).
