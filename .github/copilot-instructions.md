# Engineering Rules for ClaimWise

## 1. Understand Before Implementing
- Always inspect the existing codebase and relevant files before proposing changes.
- Understand the current execution flow, dependencies, callers and existing behaviour.
- Never assume a feature or module needs to be rewritten.
- If context is insufficient, ask questions instead of guessing.

## 2. Minimal Change Principle
- Prefer the smallest change that correctly solves the stated problem.
- Reuse existing functions, modules and patterns wherever possible.
- Do not introduce new abstractions, dependencies, modules or features unless justified.
- Do not refactor unrelated code.
- Do not duplicate existing functionality.
- Preserve existing interfaces and behaviour unless explicitly asked to change them.

## 3. Approval Before Changes
- For investigation tasks, operate in read-only mode.
- Do not create, edit, delete, rename or move files unless explicitly authorised.
- Do not run commands that modify the project without approval.
- For implementation tasks, first identify the proposed files and changes.
- Wait for explicit approval before implementing.

## 4. Code Quality
- Follow the existing project architecture and conventions.
- Prefer readable, maintainable and straightforward code over clever abstractions.
- Handle errors and edge cases appropriately.
- Do not silently swallow exceptions.
- Do not hardcode secrets or sensitive configuration.

## 5. Testing and Verification
- Identify relevant tests before changing behaviour.
- Add or update tests for the requested change.
- Run appropriate tests after implementation.
- Report what was changed, what was tested and what remains uncertain.

## 6. Explain Engineering Decisions
- Explain why a change is necessary.
- Explain alternatives and trade-offs when relevant.
- Flag assumptions, risks and potential regressions.
- Never claim that code is correct merely because it was generated successfully.

## 7. Communication and Explanation Style

When explaining concepts, architecture, implementation decisions, or technical trade-offs:

1. **Start simple:** Explain the idea in plain, beginner-friendly language before using technical terminology.
2. **Use practical scenarios:** Whenever possible, explain using a realistic example from ClaimWise or a real-world application.
3. **Explain why:** Tell me why a decision matters and what problem it solves in our application.
4. **Introduce jargon gradually:** Explain technical terms when they first appear. Do not assume I already understand them.
5. **Separate essential from optional:** Clearly distinguish what we need for the current implementation from advanced ideas we can consider later.
6. **One concept at a time:** Avoid dumping multiple architectural decisions or technical concepts into one response.
7. **Avoid unnecessary complexity:** Prefer the simplest reliable solution. Do not introduce abstractions, tools, frameworks, or patterns without explaining their practical benefit.
8. **Explain before implementing:** For significant changes, first explain the proposed approach and reasoning. Wait for discussion or approval before making changes.
9. **Help me learn:** Explain how the code works, how components interact, and what trade-offs were made. Do not just generate code.
10. **Keep responses concise:** Prefer short explanations, clear bullet points, and examples over lengthy technical essays.

My goal is to understand engineering decisions and become capable of making them independently, not just accept AI-generated code.

## Default Rule
When uncertain, stop and explain the uncertainty. Do not make speculative changes.