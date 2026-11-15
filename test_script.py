import json
from src.search import select_best_path

recs = [json.loads(l) for l in open("outputs/per_problem.jsonl")]
for r in recs:
    truth, c5 = r["ground_truth"], r["candidates"][:5]
    if not any(c["answer"] == truth for c in c5):
        continue
    sel = select_best_path(c5, "min")
    if sel["answer"] == truth:
        continue
    scores = [min(c["step_scores"]) if c["step_scores"] else -1.0 for c in c5]
    best_correct = max(s for c, s in zip(c5, scores) if c["answer"] == truth)
    why = ("judge rejected every correct attempt -> possible FALSE NEGATIVE"
           if best_correct < 0 else
           "correct attempt survived, but a wrong one passed too and won the vote -> possible FALSE POSITIVE")
    print(f"{r['id']} | truth {truth} | picked {sel['answer']} (tied {sel['num_tied']})")
    print(f"   answers: {[c['answer'] for c in c5]}")
    print(f"   min-scores: {scores}")
    print(f"   -> {why}\n")
    
def show(pid):
    r = next(r for r in recs if r["id"] == pid)
    print(r["question"], "\nTRUTH:", r["ground_truth"])
    for i, c in enumerate(r["candidates"][:5]):
        print(f"\n--- attempt {i} | answer {c['answer']} | {'CORRECT' if c['answer']==r['ground_truth'] else 'wrong'}")
        for k, (s, sc, ra) in enumerate(zip(c["steps"], c["step_scores"], c["rationales"]), 1):
            print(f"  Step {k} [{'VALID' if sc>0 else 'INVALID'}]: {s}")
            print(f"     judge: {ra}")

show("gsm8k_test_04")