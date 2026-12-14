"""
ATLAS-PF Phase 8: 20-Prompt Fixed Architecture and Infrastructure Validation Set.

Categories:
1. General Knowledge
2. Instruction Following
3. Mathematics
4. Logical Reasoning
5. Python / Code Generation
6. Algorithms
7. Short Explanation
8. Structured Output (JSON / Schema)
"""

from typing import Any, Dict, List

STAGE2_VALIDATION_PROMPTS: List[Dict[str, Any]] = [
    # 1. General Knowledge
    {
        "id": "gen_01",
        "category": "general_knowledge",
        "prompt": "What is the capital of France and what river flows through it?",
        "reference_keywords": ["Paris", "Seine"],
    },
    {
        "id": "gen_02",
        "category": "general_knowledge",
        "prompt": "Explain the difference between photosynthesis and cellular respiration in two concise sentences.",
        "reference_keywords": ["photosynthesis", "carbon dioxide", "oxygen", "glucose"],
    },
    # 2. Instruction Following
    {
        "id": "inst_01",
        "category": "instruction_following",
        "prompt": "List exactly 3 benefits of regular exercise. Do not include any introductory or concluding text, only numbered bullet points.",
        "reference_keywords": ["1.", "2.", "3."],
    },
    {
        "id": "inst_02",
        "category": "instruction_following",
        "prompt": "Rewrite the following sentence in passive voice: 'The engineering team completed the project on time.'",
        "reference_keywords": ["project", "was completed", "engineering team"],
    },
    # 3. Mathematics
    {
        "id": "math_01",
        "category": "mathematics",
        "prompt": "Solve for x: 4x - 7 = 25. Show the step-by-step calculation.",
        "reference_keywords": ["32", "8", "x = 8"],
    },
    {
        "id": "math_02",
        "category": "mathematics",
        "prompt": "What is the area of a circle with a radius of 7 cm? (Use pi = 22/7)",
        "reference_keywords": ["154", "cm^2"],
    },
    {
        "id": "math_03",
        "category": "mathematics",
        "prompt": "If a train travels 180 km in 2 hours and 15 minutes, what is its average speed in km/h?",
        "reference_keywords": ["80", "km/h", "2.25"],
    },
    # 4. Logical Reasoning
    {
        "id": "logic_01",
        "category": "logical_reasoning",
        "prompt": "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Explain your logical deduction.",
        "reference_keywords": ["does not follow", "invalid", "syllogism"],
    },
    {
        "id": "logic_02",
        "category": "logical_reasoning",
        "prompt": "Alice is taller than Bob. Charlie is shorter than Bob. Who is the tallest and who is the shortest?",
        "reference_keywords": ["Alice is the tallest", "Charlie is the shortest"],
    },
    {
        "id": "logic_03",
        "category": "logical_reasoning",
        "prompt": "A farmer needs to cross a river with a wolf, a goat, and a cabbage. If left alone, the wolf eats the goat, or the goat eats the cabbage. Describe the optimal solution.",
        "reference_keywords": ["goat first", "take goat back", "cabbage", "wolf"],
    },
    # 5. Python / Code Generation
    {
        "id": "py_01",
        "category": "python",
        "prompt": "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters.",
        "reference_keywords": ["def is_palindrome", "isalnum()", "lower()", "return"],
    },
    {
        "id": "py_02",
        "category": "python",
        "prompt": "Write a Python function `flatten_list(nested: list) -> list` that flattens an arbitrarily nested list of integers.",
        "reference_keywords": ["def flatten_list", "isinstance", "list", "extend"],
    },
    {
        "id": "py_03",
        "category": "python",
        "prompt": "Write a Python class `RunningAverage` with methods `add(val: float)` and `get() -> float` in O(1) time.",
        "reference_keywords": ["class RunningAverage", "total", "count", "def add", "def get"],
    },
    # 6. Algorithms
    {
        "id": "algo_01",
        "category": "algorithms",
        "prompt": "Explain the time and space complexity of QuickSort in best, average, and worst cases.",
        "reference_keywords": ["O(n log n)", "O(n^2)", "O(log n)", "pivot"],
    },
    {
        "id": "algo_02",
        "category": "algorithms",
        "prompt": "How does Dijkstra's algorithm find the shortest path in a weighted graph with non-negative edge weights?",
        "reference_keywords": ["priority queue", "min-heap", "relaxation", "greedy"],
    },
    # 7. Short Explanation
    {
        "id": "expl_01",
        "category": "short_explanation",
        "prompt": "Explain how the Attention mechanism in Transformer models works to someone with a basic computer science background.",
        "reference_keywords": ["Query", "Key", "Value", "weights", "softmax"],
    },
    {
        "id": "expl_02",
        "category": "short_explanation",
        "prompt": "What is the difference between TCP and UDP in computer networking?",
        "reference_keywords": ["connection-oriented", "connectionless", "reliable", "handshake", "latency"],
    },
    # 8. Structured Output (JSON / Schema)
    {
        "id": "struct_01",
        "category": "structured_output",
        "prompt": "Extract the entities from this text into valid JSON format: 'Dr. Evelyn Reed published a paper on Quantum Computing at MIT in 2024.' JSON keys: person, topic, institution, year.",
        "reference_keywords": ["Evelyn Reed", "Quantum Computing", "MIT", "2024", "{", "}"],
    },
    {
        "id": "struct_02",
        "category": "structured_output",
        "prompt": "Generate a JSON schema for a user profile containing: user_id (integer), username (string, 3-20 chars), email (valid email format), and is_active (boolean).",
        "reference_keywords": ["type", "properties", "user_id", "username", "email", "is_active"],
    },
    {
        "id": "struct_03",
        "category": "structured_output",
        "prompt": "Output a valid JSON array of 3 objects representing books with keys: title, author, published_year.",
        "reference_keywords": ["[", "]", "title", "author", "published_year"],
    },
]
