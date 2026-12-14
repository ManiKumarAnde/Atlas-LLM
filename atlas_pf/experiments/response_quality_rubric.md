# ATLAS-PF Response Quality Evaluation Rubric

This document defines the standardized, semantic 0–5 scoring rubric used in **ATLAS-PF Phase 3.1** to evaluate generated responses across architectures under identical conditions.

---

## Core Metrics (All Prompts)

### 1. Correctness (0–5)
Measures factual, technical, and mathematical accuracy of the statements in the response.
- **5 = Fully Correct**: Fully accurate with no substantive factual, mathematical, or technical errors.
- **4 = Essentially Correct**: Accurate in all core aspects; may have minor imprecision or slight vocabulary inexactness that does not mislead.
- **3 = Partially Correct**: Contains true statements but also notable omissions, partial misunderstandings, or non-critical inaccuracies.
- **2 = Significant Errors**: Contains recognizable relevant concepts, but the primary explanation or claim has major factual/technical flaws.
- **1 = Mostly Incorrect**: Almost entirely erroneous, misleading, or confused.
- **0 = Completely Incorrect**: Utterly wrong, meaningless hallucination, or irrelevant tokens.

### 2. Relevance (0–5)
Measures how directly the response addresses the prompt without digression or topic drift.
- **5 = Directly Relevant**: Targets the prompt directly with zero irrelevant filler.
- **4 = Highly Relevant**: Directly addresses the prompt with minimal tangential content.
- **3 = Moderately Relevant**: Covers the general subject area but misses the specific core focus of the prompt.
- **2 = Weakly Relevant**: Mentions related terms but fails to answer the question asked.
- **1 = Barely Relevant**: Tangential mention of domain words without addressing the prompt.
- **0 = Irrelevant**: Completely off-topic or nonsensical.

### 3. Completeness (0–5)
Measures whether the necessary components, steps, or explanations requested are present.
- **5 = Fully Complete**: Provides all essential components, mechanisms, and context requested.
- **4 = Substantially Complete**: Covers the main points thoroughly; minor details or edge cases omitted.
- **3 = Moderately Complete**: Covers basic high-level ideas but leaves key explanatory gaps.
- **2 = Incomplete**: Only provides an introductory fragment or missing major steps.
- **1 = Highly Fragmentary**: Incomplete fragment with little substance.
- **0 = Empty / Missing**: Truncated immediately, empty, or uninformative.

### 4. Instruction Following (0–5)
Measures adherence to formatting, task type (e.g. "write code", "calculate", "explain"), and constraints.
- **5 = Strict Adherence**: Fully follows requested format, task type, and implicit constraints.
- **4 = Good Adherence**: Follows main instructions with trivial format deviation.
- **3 = Partial Adherence**: Attempts the requested task type but includes unwanted commentary or slight format deviation.
- **2 = Weak Adherence**: Understands the task type but fails to execute formatted output properly.
- **1 = Poor Adherence**: Fails to follow prompt directives.
- **0 = Total Non-Adherence**: Ignores the instruction entirely.

### 5. Clarity (0–5)
Measures readability, coherence, syntax flow, and structural organization.
- **5 = Exceptionally Clear**: Fluent, coherent, well-structured, and easy to follow.
- **4 = Clear & Readable**: Coherent and readable with minor grammatical/phrasing awkwardness.
- **3 = Moderately Readable**: Understandable, but suffers from repetitive phrasing, disjointed sentences, or clumsy transitions.
- **2 = Difficult to Read**: Fragmented, repetitive loops, or poorly formed sentences.
- **1 = Severely Degraded**: Broken grammar, heavy repetition, or incoherent token sequences.
- **0 = Incoherent**: Word salad or repetitive token spam.

---

## Domain-Specific Metrics

### 6. Code Correctness (Programming Prompts: 13–16)
Evaluates syntax validity, logical structure, and automated unit test pass rate in the sandboxed environment.
- **5 = Fully Functional**: Valid Python syntax, correct logic, passes 100% of unit test cases.
- **4 = Minor Bug / Edge Case**: Valid syntax and essentially correct logic, passes majority of test cases with 1 edge-case flaw.
- **3 = Partially Functional**: Valid syntax but logical flaw that fails test cases, or missing a helper step.
- **2 = Syntax Error / Broken Logic**: Attempts the algorithm but fails Python execution (syntax error, indentation error).
- **1 = Non-Functional Pseudocode**: Fragmentary keywords without executable logic.
- **0 = No Code**: Fails to produce code.

### 7. Reasoning Correctness (Reasoning Prompts: 17–20)
Evaluates logical chain of reasoning and numerical accuracy.
- **5 = Exact Solution**: Correct step-by-step reasoning and exact numerical value / logical conclusion.
- **4 = Minor Calculation Error**: Correct reasoning path and setup, but minor arithmetic calculation slip.
- **3 = Partial Reasoning**: Identifies the correct formula or principle, but applies it incompletely.
- **2 = Flawed Reasoning**: Uses incorrect relationships or invalid premises.
- **1 = Wild Guess**: States an arbitrary number or conclusion with no logical basis.
- **0 = Incoherent**: No reasoning attempted.

---

## Overall Quality Score Formula
For general prompts:
$$\text{Quality Score} = \text{mean}(\text{Correctness}, \text{Relevance}, \text{Completeness}, \text{Instruction Following}, \text{Clarity})$$

For programming prompts:
$$\text{Programming Quality Score} = \text{mean}(\text{Correctness}, \text{Relevance}, \text{Instruction Following}, \text{Clarity}, \text{Code Correctness})$$

For reasoning prompts:
$$\text{Reasoning Quality Score} = \text{mean}(\text{Correctness}, \text{Relevance}, \text{Instruction Following}, \text{Clarity}, \text{Reasoning Correctness})$$
