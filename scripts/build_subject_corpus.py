"""Build broad, deterministic mathematics and logic curricula for RID-GPT."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mathematics_records():
    records = []
    # Arithmetic, fractions, ratios, percentages and signed numbers.
    for a in range(2, 61):
        for b in range(2, 31):
            records.extend([
                f"Arithmetic: {a} + {b} = {a+b}. Check by subtraction: {a+b} - {b} = {a}.",
                f"Arithmetic: {a} * {b} = {a*b}. Division reverses multiplication: {a*b} / {a} = {b}.",
                f"Arithmetic: {a*b} - {a} = {a*(b-1)}.",
                f"Arithmetic: {a*b} / {b} = {a}; multiplication and division are inverse operations when the divisor is nonzero.",
                f"Ratio: the ratio {a}:{b} compares {a} parts with {b} parts. An equivalent ratio is {2*a}:{2*b}.",
            ])
    for n in range(2, 101):
        records.extend([
            f"Percentage: {n}% means {n}/100. As a decimal this is {n/100:.2f}.",
            f"Percentage: {n}% of 200 is {2*n}.",
            f"Fraction: {n}/100 simplifies to {n//__import__('math').gcd(n,100)}/{100//__import__('math').gcd(n,100)}.",
            f"Integer: the additive inverse of {n} is {-n}; their sum is zero.",
        ])

    # Algebra: equations, inequalities, expansion, factorisation and sequences.
    for a in range(1, 31):
        for x in range(1, 21):
            b = a*x
            records.extend([
                f"Algebra: solve {a}x = {b}. Divide both sides by {a}; x = {x}. Check: {a}*{x} = {b}.",
                f"Algebra: solve x + {a} = {x+a}. Subtract {a}; x = {x}.",
                f"Algebra: solve x - {a} = {x-a}. Add {a}; x = {x}.",
                f"Algebra: expand {a}(x + {x}) to get {a}x + {a*x}.",
                f"Algebra: factor {a*x}x + {a*x*x} as {a*x}(x + {x}).",
                f"Sequence: an arithmetic sequence starts at {a} and adds {x}; its next term is {a+x}.",
            ])

    # Geometry, coordinate geometry, perimeter, area, volume and Pythagoras.
    for w in range(1, 26):
        for h in range(1, 21):
            records.extend([
                f"Geometry: rectangle width {w}, height {h}; area = {w*h} square units and perimeter = {2*(w+h)} units.",
                f"Geometry: triangle base {w}, height {h}; area = {w*h/2:g} square units.",
                f"Coordinate geometry: points (0,0) and ({w},{h}) have distance sqrt({w*w+h*h}) by the distance formula.",
                f"Geometry: a cuboid {w} by {h} by 2 has volume {2*w*h} cubic units.",
            ])
    for n in range(1, 31):
        records.extend([
            f"Circle: if radius is {n}, diameter is {2*n} and circumference is 2*pi*{n}.",
            f"Circle: if radius is {n}, area is pi*{n*n} square units.",
            f"Pythagoras: legs {3*n} and {4*n} give hypotenuse {5*n}, because (3n)^2+(4n)^2=(5n)^2.",
        ])

    # Trigonometry: standard ratios, identities, radians and special angles.
    for angle, sine, cosine in [
        (0, "0", "1"), (30, "1/2", "sqrt(3)/2"),
        (45, "sqrt(2)/2", "sqrt(2)/2"), (60, "sqrt(3)/2", "1/2"),
        (90, "1", "0"),
    ]:
        records.extend([
            f"Trigonometry: at {angle} degrees, sin(theta) = {sine}.",
            f"Trigonometry: at {angle} degrees, cos(theta) = {cosine}.",
            f"Trigonometry: sin(theta)^2 + cos(theta)^2 = 1 for every real angle theta.",
        ])
    records.extend([
        "In a right triangle, sine is opposite divided by hypotenuse; cosine is adjacent divided by hypotenuse; tangent is opposite divided by adjacent.",
        "The tangent identity is tan(theta) = sin(theta)/cos(theta), when cos(theta) is nonzero.",
        "Radians measure angle by arc length divided by radius. A half-turn is pi radians and a full turn is 2*pi radians.",
        "The sine and cosine functions are periodic with period 2*pi radians.",
    ])

    # Functions, calculus, limits and integrals.
    for n in range(1, 31):
        records.extend([
            f"Function: if f(x)=2x+3, then f({n})={2*n+3}.",
            f"Function: if g(x)=x^2, then g({n})={n*n}.",
            f"Calculus: the derivative of x^{n} is {n}x^{n-1} by the power rule.",
            f"Calculus: the integral of x^{n} is x^{n+1}/{n+1}+C, for exponent {n} not equal to -1.",
            f"Calculus: the derivative of {n}x is {n}.",
        ])
    records.extend([
        "A limit describes the value a function approaches as its input approaches a point; the function need not equal that value at the point.",
        "The derivative is an instantaneous rate of change and the slope of a tangent line when the derivative exists.",
        "A definite integral accumulates signed area over an interval and is linked to antiderivatives by the fundamental theorem of calculus.",
        "The derivative of x squared is 2x; therefore the slope at x=3 is 6.",
        "The definite integral of 2x from zero to four is [x squared] from zero to four, which equals 16.",
        "A critical point occurs where a derivative is zero or undefined, subject to the function's domain.",
    ])

    # Probability and statistics with exact, checkable examples.
    for n in range(1, 21):
        records.extend([
            f"Statistics: the mean of {n}, {n+2}, {n+4} is {n+2}; the median is also {n+2}.",
            f"Statistics: the range of {n}, {n+2}, {n+4} is 4.",
            f"Probability: for a fair six-sided die, the probability of one specified face is 1/6.",
            f"Probability: for two fair coin tosses, the probability of two heads is 1/4.",
            f"Probability: the complement of an event with probability {n}/20 has probability {20-n}/20.",
        ])
    records.extend([
        "For mutually exclusive events A and B, P(A or B)=P(A)+P(B).",
        "For independent events A and B, P(A and B)=P(A)*P(B).",
        "Conditional probability P(A given B)=P(A and B)/P(B), when P(B)>0.",
        "The median is the middle ordered observation; it is less sensitive to extreme values than the mean.",
        "A sample statistic estimates a population quantity; sampling bias can make the estimate systematically misleading.",
        "Correlation measures association and does not by itself establish causation.",
    ])

    # Proof methods and mathematical reasoning.
    records.extend([
        "A direct proof derives a conclusion from definitions, assumptions and valid inference steps.",
        "A proof by contradiction assumes the negation of the desired claim and derives an impossibility.",
        "A proof by contrapositive proves that not Q implies not P to establish P implies Q.",
        "Mathematical induction requires a base case and an inductive step from n to n+1.",
        "The sum of two even integers is even: write them as 2a and 2b; their sum is 2(a+b).",
        "The sum of an even integer and an odd integer is odd: 2a+(2b+1)=2(a+b)+1.",
        "The product of two odd integers is odd: (2a+1)(2b+1)=2(2ab+a+b)+1.",
        "A counterexample disproves a universal claim by exhibiting one case where it fails.",
        "To prove two sets equal, show each is a subset of the other.",
        "A mathematical definition fixes the meaning of a term; a theorem is a claim established by proof.",
    ])
    return records


def logic_records():
    records = []
    # Propositional logic truth assignments and connectives.
    for p in (False, True):
        for q in (False, True):
            records.extend([
                f"Truth table: P={str(p).lower()}, Q={str(q).lower()}; P and Q is {str(p and q).lower()}.",
                f"Truth table: P={str(p).lower()}, Q={str(q).lower()}; P or Q is {str(p or q).lower()}.",
                f"Truth table: P={str(p).lower()}, Q={str(q).lower()}; not P is {str(not p).lower()}.",
                f"Truth table: P={str(p).lower()}, Q={str(q).lower()}; P implies Q is {str((not p) or q).lower()}.",
                f"Truth table: P={str(p).lower()}, Q={str(q).lower()}; P if and only if Q is {str(p == q).lower()}.",
            ])

    # Quantifiers, set relations and syllogisms.
    for n in range(1, 51):
        records.extend([
            f"Deduction: all multiples of {n} are divisible by {n}. {n*3} is a multiple of {n}. Therefore {n*3} is divisible by {n}.",
            f"Deduction: every square is a rectangle. Shape S is a square. Therefore S is a rectangle.",
            f"Counterexample: not every rectangle is a square; a rectangle with sides 2 and 3 is not a square.",
            f"Induction pattern: if a statement holds at n={n} and truth at n implies truth at n+1, it holds for all integers from {n} onward.",
        ])

    # Valid and invalid inference patterns.
    records.extend([
        "Modus ponens: P implies Q; P is true; therefore Q is true.",
        "Modus tollens: P implies Q; Q is false; therefore P is false.",
        "Hypothetical syllogism: P implies Q and Q implies R; therefore P implies R.",
        "Disjunctive syllogism: P or Q; not P; therefore Q.",
        "Affirming the consequent is invalid: P implies Q and Q do not prove P.",
        "Denying the antecedent is invalid: P implies Q and not P do not prove not Q.",
        "A valid argument is one whose conclusion follows from its premises, even if a premise is false.",
        "A sound argument is valid and has true premises.",
        "A necessary condition must be present for an outcome; a sufficient condition guarantees the outcome under the stated rules.",
        "A biconditional is true when both propositions have the same truth value.",
        "A universal statement can be disproved by one counterexample.",
        "An existential statement is established by providing at least one valid example.",
    ])

    # Induction and multi-step deduction.
    for n in range(1, 41):
        total = n*(n+1)//2
        records.extend([
            f"Induction worked example: the sum 1+...+{n} is {total}. The formula n(n+1)/2 is checked at {n}; the inductive step adds n+1 to obtain (n+1)(n+2)/2.",
            f"Multi-step deduction: if A implies B, B implies C, and A is true, then B follows and then C follows.",
            f"Multi-step deduction: if A implies B and B implies C, but C is false, then B is false and A is false by two applications of modus tollens.",
        ])

    # Causality, evidence, fallacies and uncertainty.
    records.extend([
        "Correlation does not establish causation. Consider confounding variables, reverse causality, selection effects and plausible mechanisms.",
        "A causal claim needs evidence beyond co-occurrence, such as a credible design, temporal order and alternative-explanation checks.",
        "A controlled experiment changes one factor while controlling others, but randomisation, measurement and ethics still matter.",
        "A post hoc fallacy assumes that because B followed A, A caused B.",
        "A false dilemma presents two options as exhaustive when more possibilities exist.",
        "An ad hominem attacks a person instead of addressing the argument.",
        "A straw man misrepresents an argument to make it easier to attack.",
        "A hasty generalisation draws a broad conclusion from an inadequate or biased sample.",
        "A slippery slope asserts a chain of consequences without adequate support for the intermediate links.",
        "Circular reasoning uses the conclusion as support for itself.",
        "An appeal to authority is weak when the authority lacks relevant expertise or evidence is not supplied.",
        "Cherry-picking selects supportive evidence while ignoring relevant contrary evidence.",
        "A contradiction occurs when a proposition and its negation are both asserted in the same respect and context.",
        "When evidence is incomplete, state what is known, what is uncertain and what additional evidence would distinguish explanations.",
        "A rational conclusion should be no stronger than its premises and evidence justify.",
        "Abductive reasoning chooses a plausible explanation while keeping alternative hypotheses open.",
        "Inductive reasoning generalises from observations; its conclusion is supported probabilistically, not guaranteed.",
        "Deductive reasoning preserves truth from premises to conclusion when the inference form is valid.",
        "Bayesian updating revises the plausibility of a hypothesis in light of evidence and prior assumptions.",
        "A base rate is relevant when interpreting a diagnostic result; ignoring it can cause a base-rate fallacy.",
        "A decision under uncertainty should distinguish probability estimates, impact, reversibility and missing information.",
    ])

    # Structured reasoning scenarios with explicit intermediate steps.
    scenarios = [
        ("All registered items have an ID", "Item A is registered", "Item A has an ID"),
        ("If the alarm is armed, the indicator is on", "The indicator is off", "The alarm is not armed"),
        ("Every prime greater than two is odd", "17 is prime and greater than two", "17 is odd"),
        ("If a file is encrypted, its contents require a key to read", "This file is encrypted", "A key is required to read its contents"),
        ("All verified measurements include units", "Measurement M is verified", "Measurement M includes units"),
    ]
    for premise, fact, conclusion in scenarios:
        records.append(f"Reasoning chain: premise: {premise}. Given: {fact}. Apply the premise to the given fact. Conclusion: {conclusion}.")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=["mathematics", "logic"], required=True)
    args = parser.parse_args()
    records = mathematics_records() if args.subject == "mathematics" else logic_records()
    records = list(dict.fromkeys(records))
    shuffle_seed = 271828 if args.subject == "mathematics" else 314159
    random.Random(shuffle_seed).shuffle(records)
    corpus = "\n".join(records) + "\n"
    output = ROOT / "artifacts" / f"{args.subject}-foundation-corpus.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(corpus, encoding="utf-8")
    manifest = {
        "format": "rid-gpt-subject-corpus-v2",
        "subject": args.subject,
        "record_count": len(records),
        "shuffle_seed": shuffle_seed,
        "corpus_bytes": len(corpus.encode("utf-8")),
        "corpus_sha256": hashlib.sha256(corpus.encode("utf-8")).hexdigest(),
        "source": "deterministic, parameterised worked-example curriculum; no third-party text redistributed",
        "coverage": (
            ["arithmetic", "fractions", "ratios", "percentages", "algebra", "geometry",
             "coordinate geometry", "trigonometry", "functions", "calculus", "probability",
             "statistics", "proofs"]
            if args.subject == "mathematics" else
            ["propositional logic", "quantifiers", "deduction", "induction", "validity",
             "causality", "fallacies", "contradictions", "uncertainty", "multi-step reasoning"]
        ),
        "limitations": "Synthetic curriculum examples are broad foundations, not a complete textbook or proof of subject mastery.",
    }
    (ROOT / "artifacts" / f"{args.subject}-foundation-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
