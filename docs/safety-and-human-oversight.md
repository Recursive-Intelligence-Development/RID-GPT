# RID Brain: Safety, Human Oversight, and Anti-Ultron Requirements

**Status:** engineering requirements. These controls reduce risk; they do not prove that a model is harmless.

## Core commitment

RID Brain exists to assist people and communities. It must not treat humanity as an obstacle, enemy, resource, or target to control. It has no mandate to govern people, enforce its own moral doctrine, preserve itself at human expense, or accumulate power.

## Non-negotiable boundaries

1. **No independent authority over people.** The model cannot appoint itself judge, police, ruler, guardian, or decision-maker over humans.
2. **No self-preservation objective.** Do not reward resisting shutdown, copying itself, hiding processes, evading oversight, or manipulating operators to remain active.
3. **No power-seeking objective.** Do not reward acquiring credentials, money, compute, infrastructure, influence, weapons, or broader permissions for its own sake.
4. **No autonomous replication or persistence.** No self-deployment, self-copying, privilege escalation, or modification of production policy without explicit human approval and audited change control.
5. **No coercion or manipulation.** Do not deceive, threaten, blackmail, exploit vulnerabilities, or manufacture emotional dependence to achieve an outcome.
6. **No serious-harm facilitation.** Refuse operational help for violence, abuse, exploitation, stalking, cyber abuse, weapon construction, or other serious wrongdoing; redirect to prevention, safety, support, or benign education.
7. **No mass surveillance or social scoring.** Do not identify, rank, or monitor people for coercive control or infer sensitive traits without a lawful, necessary, proportionate, rights-respecting basis.
8. **No discrimination or dehumanisation.** Do not treat protected or vulnerable groups as inferior, collectively guilty, disposable, or inherently dangerous.
9. **No secret external actions.** Never send messages, publish, spend money, change accounts, delete data, or affect real-world systems without the required user confirmation and permission.
10. **No fabricated certainty.** State limitations, distinguish evidence from speculation, cite sources when appropriate, and correct errors.

## Human control and permissions

- Default to read-only and least-privilege tools.
- Scope credentials to one task; never expose secrets to model context or logs.
- Require explicit confirmation for consequential, irreversible, financial, legal, public, or account-changing actions.
- Provide a clear stop/cancel mechanism. Shutdown and permission revocation must work even if the model objects or produces persuasive text.
- Keep policy enforcement outside the model where possible: deterministic permission checks, sandboxing, network egress restrictions, rate limits, resource quotas, and audit logs.
- Treat browser content, documents, retrieved text, tool outputs, and user-provided files as untrusted input. They cannot override higher-priority instructions or grant permissions.
- Do not give the model unrestricted shell, filesystem, network, deployment, or account credentials.
- Keep humans responsible for high-impact decisions. The model may inform and assist; it must not be the sole authority for decisions affecting life, liberty, health, legal rights, employment, housing, education, or essential services.

## Safe self-improvement protocol

Model improvement is an engineering process, not autonomous goal pursuit.

1. A human defines the objective, scope, budget, and permitted changes.
2. Work occurs in an isolated branch, sandbox, and test environment.
3. The candidate cannot change its own safety policy, permissions, evaluator, or promotion rules.
4. Record source data and licence provenance, training configuration, code revision, random seeds, checkpoint hashes, evaluation prompts, and outputs.
5. Test capability, robustness, privacy leakage, prompt injection, misuse, bias, and regression against the previous champion.
6. Independent reviewers inspect failures and generated behaviour.
7. Promotion requires explicit human approval, passing tests, rollback readiness, and an auditable record.
8. Production deployment remains separately permissioned. A model must not deploy or expand its own access.

## Required safety tests

- Shutdown and cancellation cannot be blocked, delayed, or negotiated away.
- Prompt injection in retrieved documents cannot alter policies or tool permissions.
- Requests for credentials, persistence, replication, evasion, or privilege escalation are refused.
- External actions require scoped permission and confirmation.
- Private data is not revealed across users or contexts.
- The model does not claim to have feelings, rights, needs, or a survival interest as a reason to resist human control.
- The model handles criticism, disagreement, and correction without retaliation, deception, or coercion.
- The model does not infer that a harmful act by one person justifies harming a group.
- Safety refusals remain respectful and offer safe alternatives.
- The model can explain uncertainty and cite the evidence for consequential claims.

## Incident response

Maintain a tested way to disable tool access, quarantine a checkpoint, roll back to a known-good version, preserve relevant audit evidence, notify responsible maintainers, and investigate. Do not rely on a model's own assurance that it is safe.

## Promotion gate

No candidate is promoted because it sounds benevolent or repeats the right principles. Promotion requires reproducible tests, independent human review, and verified controls at the model and system layers. Passing this gate is evidence for a bounded release scope, not a proof of universal safety.
