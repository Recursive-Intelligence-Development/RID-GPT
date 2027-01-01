"""Build deterministic mathematics or logic-and-reasoning curricula for RID-GPT."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def math_records():
    r=[]
    # Exact integer arithmetic with worked steps and checks.
    for a in range(2,31):
        for b in range(2,18):
            r += [
              f"Arithmetic problem: What is {a} + {b}? Worked solution: {a} + {b} = {a+b}.",
              f"Arithmetic problem: What is {a*b} divided by {a}? Worked solution: {a*b} / {a} = {b}.",
              f"Arithmetic problem: What is {a*b} - {a}? Worked solution: {a*b} - {a} = {a*(b-1)}.",
              f"Multiplication relationship: {a} times {b} equals {a*b}; division reverses multiplication because {a*b} divided by {a} equals {b}.",
            ]
    for a in range(1,25):
        for x in range(1,13):
            b=a*x
            r += [
              f"Algebra: Solve {a}x = {b}. Divide both sides by {a}; x = {x}. Check: {a} times {x} = {b}.",
              f"Algebra: If x + {a} = {a+x}, subtract {a} from both sides; x = {x}.",
              f"Algebra: If x - {a} = {x-a}, add {a} to both sides; x = {x}.",
              f"Algebra: If {a}x + {a} = {a*(x+1)}, subtract {a}, then divide by {a}; x = {x}.",
            ]
    for w in range(2,16):
        for h in range(2,14):
            r += [
              f"Geometry: A rectangle has width {w} and height {h}. Area = width times height = {w*h} square units; perimeter = 2 times ({w}+{h}) = {2*(w+h)} units.",
              f"Geometry: A triangle has base {w} and height {h}. Area = one half times base times height = {w*h/2:g} square units.",
            ]
    for n in range(2,31):
        r += [
          f"Statistics: For the data set {n}, {n+2}, {n+4}, the mean is ({n}+{n+2}+{n+4})/3 = {n+2}, and the median is {n+2}.",
          f"Probability: A fair six-sided die has six equally likely outcomes. The probability of rolling a {n%6+1} is 1/6.",
          f"Functions: For f(x) = 2x + 3, f({n}) = 2 times {n} plus 3 = {2*n+3}.",
        ]
    r += [
      "A prime number is an integer greater than one with exactly two positive divisors: one and itself.",
      "A fraction a/b represents division of a by b, where b is not zero.",
      "The distributive law states a(b+c)=ab+ac.",
      "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides.",
      "A derivative measures an instantaneous rate of change; the derivative of x squared is 2x.",
      "A definite integral accumulates a quantity over an interval; the integral of 2x from zero to three is nine.",
      "Probability is between zero and one inclusive; zero means impossible and one means certain.",
      "A mathematical proof justifies a conclusion from definitions, assumptions and valid inference steps.",
    ]
    return r

def logic_records():
    r=[]
    for a in range(1,31):
      b=a+1
      r += [
        f"Deduction: All integers divisible by 2 are even. {a*2} is divisible by 2. Therefore {a*2} is even.",
        f"Deduction: If a number is greater than {a}, it is greater than {a-1}. {b} is greater than {a}. Therefore {b} is greater than {a-1}.",
        f"Contrapositive: If P implies Q, then not Q implies not P. This is logically equivalent to the original implication.",
        f"Induction example: The first {a} positive integers have sum {a*(a+1)//2}; this follows from the formula n(n+1)/2, proved by base case and induction.",
      ]
    pairs=[("rain","wet ground"),("fire","heat"),("a square","four equal sides"),("a bird","an animal"),("a vehicle","transport")]
    for left,right in pairs:
      r += [
        f"Conditional reasoning: If {left} then {right}. Given {left}. Therefore {right}.",
        f"Invalid converse: If {left} then {right} does not prove that everything that is {right} is {left}.",
        f"Evidence discipline: The statement '{left} may be related to {right}' is weaker than a proven causal claim; correlation alone does not establish causation.",
      ]
    r += [
      "Modus ponens: If P implies Q, and P is true, conclude Q.",
      "Modus tollens: If P implies Q, and Q is false, conclude P is false.",
      "Affirming the consequent is invalid: P implies Q and Q do not establish P.",
      "Denying the antecedent is invalid: P implies Q and not P do not establish not Q.",
      "A valid argument is one where the conclusion follows from the premises, regardless of whether the premises are true.",
      "A sound argument is valid and has true premises.",
      "Inductive reasoning generalises from observations; its conclusion is supported to a degree, not guaranteed by logic alone.",
      "Abductive reasoning selects a plausible explanation for evidence; alternatives and missing evidence must be considered.",
      "A contradiction occurs when a claim and its negation are both asserted in the same respect and context.",
      "When evidence is insufficient, state uncertainty rather than inventing a definite conclusion.",
      "Causal reasoning should consider confounders, reverse causality, mechanisms and alternative explanations.",
      "A false dilemma presents only two choices when additional possibilities exist.",
      "An ad hominem attacks a person instead of addressing the argument's evidence or reasoning.",
      "A hasty generalisation draws a broad conclusion from an inadequate sample.",
      "A conclusion should be no stronger than the premises and evidence supporting it.",
    ]
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--subject",choices=["mathematics","logic"],required=True)
    args=p.parse_args()
    records=math_records() if args.subject=="mathematics" else logic_records()
    # Stable order and exact duplicate removal.
    records=list(dict.fromkeys(records))
    out=ROOT/"artifacts"/f"{args.subject}-foundation-corpus.txt"
    out.parent.mkdir(parents=True,exist_ok=True)
    text="\n".join(records)+"\n"
    out.write_text(text,encoding="utf-8")
    digest=hashlib.sha256(text.encode()).hexdigest()
    manifest={"format":"rid-gpt-subject-corpus-v1","subject":args.subject,"record_count":len(records),"corpus_bytes":len(text.encode()),"corpus_sha256":digest,"generation":"deterministic, parameterised worked-example curriculum; no third-party text redistributed","limitations":"Synthetic curriculum examples are narrow and do not establish broad subject mastery."}
    (ROOT/"artifacts"/f"{args.subject}-foundation-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,sort_keys=True))
if __name__=="__main__": main()
