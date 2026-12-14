"""
ATLAS-PF Phase 8: Fixed 100-Prompt Zero-Shot Evaluation Suite.

Contains exactly 100 carefully constructed prompts across 5 core capability categories:
1. General Knowledge (20 prompts)
2. Logical Reasoning (20 prompts)
3. Mathematics & Arithmetic (20 prompts)
4. Python & Programming (20 prompts)
5. Instruction Following & Constraint Compliance (20 prompts)

Each prompt includes an objective reference target and scoring metadata.
"""

from typing import Any, Dict, List

STAGE3_VALIDATION_PROMPTS_100: List[Dict[str, Any]] = [
    # =========================================================================
    # 1. GENERAL KNOWLEDGE (20 Prompts)
    # =========================================================================
    {"id": "gen_01", "category": "general_knowledge", "prompt": "What is the capital of France and what river flows through it?", "expected_keywords": ["Paris", "Seine"], "eval_type": "keyword_match"},
    {"id": "gen_02", "category": "general_knowledge", "prompt": "What element has the chemical symbol 'Au' on the periodic table?", "expected_keywords": ["Gold"], "eval_type": "keyword_match"},
    {"id": "gen_03", "category": "general_knowledge", "prompt": "Who proposed the general theory of relativity in 1915?", "expected_keywords": ["Albert Einstein", "Einstein"], "eval_type": "keyword_match"},
    {"id": "gen_04", "category": "general_knowledge", "prompt": "Which planet in our solar system is known as the Red Planet?", "expected_keywords": ["Mars"], "eval_type": "keyword_match"},
    {"id": "gen_05", "category": "general_knowledge", "prompt": "What is the longest river in the world?", "expected_keywords": ["Nile"], "eval_type": "keyword_match"},
    {"id": "gen_06", "category": "general_knowledge", "prompt": "What is the primary gas found in Earth's atmosphere?", "expected_keywords": ["Nitrogen"], "eval_type": "keyword_match"},
    {"id": "gen_07", "category": "general_knowledge", "prompt": "In what year did the Apollo 11 moon landing take place?", "expected_keywords": ["1969"], "eval_type": "keyword_match"},
    {"id": "gen_08", "category": "general_knowledge", "prompt": "What is the hardest naturally occurring mineral on Earth?", "expected_keywords": ["Diamond"], "eval_type": "keyword_match"},
    {"id": "gen_09", "category": "general_knowledge", "prompt": "Which ocean is the largest by surface area?", "expected_keywords": ["Pacific"], "eval_type": "keyword_match"},
    {"id": "gen_10", "category": "general_knowledge", "prompt": "What organelle is commonly referred to as the powerhouse of the cell?", "expected_keywords": ["Mitochondria", "Mitochondrion"], "eval_type": "keyword_match"},
    {"id": "gen_11", "category": "general_knowledge", "prompt": "Who wrote the play 'Hamlet'?", "expected_keywords": ["William Shakespeare", "Shakespeare"], "eval_type": "keyword_match"},
    {"id": "gen_12", "category": "general_knowledge", "prompt": "What is the freezing point of water in degrees Celsius?", "expected_keywords": ["0", "zero"], "eval_type": "keyword_match"},
    {"id": "gen_13", "category": "general_knowledge", "prompt": "What is the currency of Japan?", "expected_keywords": ["Yen"], "eval_type": "keyword_match"},
    {"id": "gen_14", "category": "general_knowledge", "prompt": "Which continent contains the Sahara Desert?", "expected_keywords": ["Africa"], "eval_type": "keyword_match"},
    {"id": "gen_15", "category": "general_knowledge", "prompt": "What is the speed of light in vacuum in km/s (approximately)?", "expected_keywords": ["300,000", "299,792"], "eval_type": "keyword_match"},
    {"id": "gen_16", "category": "general_knowledge", "prompt": "What blood type is known as the universal donor for red blood cells?", "expected_keywords": ["O negative", "O-", "O"], "eval_type": "keyword_match"},
    {"id": "gen_17", "category": "general_knowledge", "prompt": "Who painted the Mona Lisa?", "expected_keywords": ["Leonardo da Vinci", "da Vinci"], "eval_type": "keyword_match"},
    {"id": "gen_18", "category": "general_knowledge", "prompt": "What is the chemical formula for table salt?", "expected_keywords": ["NaCl", "Sodium chloride"], "eval_type": "keyword_match"},
    {"id": "gen_19", "category": "general_knowledge", "prompt": "What country has the largest land area in the world?", "expected_keywords": ["Russia"], "eval_type": "keyword_match"},
    {"id": "gen_20", "category": "general_knowledge", "prompt": "What is the main function of red blood cells?", "expected_keywords": ["Oxygen", "carry oxygen"], "eval_type": "keyword_match"},

    # =========================================================================
    # 2. LOGICAL REASONING (20 Prompts)
    # =========================================================================
    {"id": "logic_01", "category": "logical_reasoning", "prompt": "All mammals are warm-blooded. All dogs are mammals. Are all dogs warm-blooded? Answer 'Yes' or 'No'.", "expected_answer": "Yes", "eval_type": "exact_or_substring"},
    {"id": "logic_02", "category": "logical_reasoning", "prompt": "If it rains, the grass gets wet. The grass is dry. Did it rain? Answer 'No' or 'Yes'.", "expected_answer": "No", "eval_type": "exact_or_substring"},
    {"id": "logic_03", "category": "logical_reasoning", "prompt": "A is taller than B. B is taller than C. Is C taller than A? Answer 'Yes' or 'No'.", "expected_answer": "No", "eval_type": "exact_or_substring"},
    {"id": "logic_04", "category": "logical_reasoning", "prompt": "Some roses are red. All red things are vibrant. Are some roses vibrant? Answer 'Yes' or 'No'.", "expected_answer": "Yes", "eval_type": "exact_or_substring"},
    {"id": "logic_05", "category": "logical_reasoning", "prompt": "Statement: 'If X is true, then Y is false.' Given X is true, what is the truth value of Y? Answer 'False' or 'True'.", "expected_answer": "False", "eval_type": "exact_or_substring"},
    {"id": "logic_06", "category": "logical_reasoning", "prompt": "If no reptiles have feathers, and all snakes are reptiles, do any snakes have feathers? Answer 'Yes' or 'No'.", "expected_answer": "No", "eval_type": "exact_or_substring"},
    {"id": "logic_07", "category": "logical_reasoning", "prompt": "John is older than Mary. Mary is older than Dave. Who is the youngest?", "expected_answer": "Dave", "eval_type": "exact_or_substring"},
    {"id": "logic_08", "category": "logical_reasoning", "prompt": "Look at this series: 2, 4, 8, 16, 32, __. What number comes next?", "expected_answer": "64", "eval_type": "exact_or_substring"},
    {"id": "logic_09", "category": "logical_reasoning", "prompt": "Look at this series: 3, 6, 9, 12, 15, __. What number comes next?", "expected_answer": "18", "eval_type": "exact_or_substring"},
    {"id": "logic_10", "category": "logical_reasoning", "prompt": "Look at this series: 1, 1, 2, 3, 5, 8, 13, __. What is the next Fibonacci number?", "expected_answer": "21", "eval_type": "exact_or_substring"},
    {"id": "logic_11", "category": "logical_reasoning", "prompt": "If all squares are rectangles, and all rectangles are polygons, are all squares polygons? Answer 'Yes' or 'No'.", "expected_answer": "Yes", "eval_type": "exact_or_substring"},
    {"id": "logic_12", "category": "logical_reasoning", "prompt": "Tom is to the left of Jerry. Spike is to the right of Jerry. Who is in the middle?", "expected_answer": "Jerry", "eval_type": "exact_or_substring"},
    {"id": "logic_13", "category": "logical_reasoning", "prompt": "If yesterday was Tuesday, what day of the week is tomorrow?", "expected_answer": "Thursday", "eval_type": "exact_or_substring"},
    {"id": "logic_14", "category": "logical_reasoning", "prompt": "An electric train is traveling north at 60 mph. The wind is blowing south at 20 mph. Which direction does the smoke blow? (Think carefully!)", "expected_answer": "no smoke", "eval_type": "substring_ci"},
    {"id": "logic_15", "category": "logical_reasoning", "prompt": "If either A or B is true, and A is false, what is the status of B? Answer 'True' or 'False'.", "expected_answer": "True", "eval_type": "exact_or_substring"},
    {"id": "logic_16", "category": "logical_reasoning", "prompt": "Every prime number greater than 2 is odd. 17 is a prime number greater than 2. Is 17 odd? Answer 'Yes' or 'No'.", "expected_answer": "Yes", "eval_type": "exact_or_substring"},
    {"id": "logic_17", "category": "logical_reasoning", "prompt": "If today is Friday, what day of the week will it be 3 days from now?", "expected_answer": "Monday", "eval_type": "exact_or_substring"},
    {"id": "logic_18", "category": "logical_reasoning", "prompt": "Box A is heavier than Box B. Box C is lighter than Box B. Which box is the heaviest?", "expected_answer": "Box A", "eval_type": "exact_or_substring"},
    {"id": "logic_19", "category": "logical_reasoning", "prompt": "All blips are blops. All blops are bleeps. Therefore, are all blips bleeps? Answer 'Yes' or 'No'.", "expected_answer": "Yes", "eval_type": "exact_or_substring"},
    {"id": "logic_20", "category": "logical_reasoning", "prompt": "If NOT(A AND B) is True, and A is True, what must B be? Answer 'False' or 'True'.", "expected_answer": "False", "eval_type": "exact_or_substring"},

    # =========================================================================
    # 3. MATHEMATICS (20 Prompts)
    # =========================================================================
    {"id": "math_01", "category": "mathematics", "prompt": "Calculate: 45 + 57 = ?", "expected_number": 102, "eval_type": "numerical"},
    {"id": "math_02", "category": "mathematics", "prompt": "Calculate: 144 / 12 = ?", "expected_number": 12, "eval_type": "numerical"},
    {"id": "math_03", "category": "mathematics", "prompt": "Calculate: 15 * 14 = ?", "expected_number": 210, "eval_type": "numerical"},
    {"id": "math_04", "category": "mathematics", "prompt": "Solve for x: 3x + 9 = 24. What is the value of x?", "expected_number": 5, "eval_type": "numerical"},
    {"id": "math_05", "category": "mathematics", "prompt": "What is 25% of 240?", "expected_number": 60, "eval_type": "numerical"},
    {"id": "math_06", "category": "mathematics", "prompt": "What is the square of 17?", "expected_number": 289, "eval_type": "numerical"},
    {"id": "math_07", "category": "mathematics", "prompt": "What is the cube root of 216?", "expected_number": 6, "eval_type": "numerical"},
    {"id": "math_08", "category": "mathematics", "prompt": "Solve for y: 2y - 14 = 36. What is the value of y?", "expected_number": 25, "eval_type": "numerical"},
    {"id": "math_09", "category": "mathematics", "prompt": "What is 7 factorial (7!)?", "expected_number": 5040, "eval_type": "numerical"},
    {"id": "math_10", "category": "mathematics", "prompt": "What is the sum of angles in a triangle in degrees?", "expected_number": 180, "eval_type": "numerical"},
    {"id": "math_11", "category": "mathematics", "prompt": "Calculate: 99 * 8 = ?", "expected_number": 792, "eval_type": "numerical"},
    {"id": "math_12", "category": "mathematics", "prompt": "If a right-angled triangle has legs of length 3 and 4, what is the length of the hypotenuse?", "expected_number": 5, "eval_type": "numerical"},
    {"id": "math_13", "category": "mathematics", "prompt": "What is the greatest common divisor (GCD) of 36 and 48?", "expected_number": 12, "eval_type": "numerical"},
    {"id": "math_14", "category": "mathematics", "prompt": "What is the least common multiple (LCM) of 6 and 8?", "expected_number": 24, "eval_type": "numerical"},
    {"id": "math_15", "category": "mathematics", "prompt": "Calculate: 2^10 = ?", "expected_number": 1024, "eval_type": "numerical"},
    {"id": "math_16", "category": "mathematics", "prompt": "What is 15% of 80?", "expected_number": 12, "eval_type": "numerical"},
    {"id": "math_17", "category": "mathematics", "prompt": "If a rectangle has length 12 cm and width 7 cm, what is its perimeter in cm?", "expected_number": 38, "eval_type": "numerical"},
    {"id": "math_18", "category": "mathematics", "prompt": "What is the value of 5! (5 factorial)?", "expected_number": 120, "eval_type": "numerical"},
    {"id": "math_19", "category": "mathematics", "prompt": "Solve: (8 + 4) * (10 - 6) = ?", "expected_number": 48, "eval_type": "numerical"},
    {"id": "math_20", "category": "mathematics", "prompt": "What is 500 divided by 25?", "expected_number": 20, "eval_type": "numerical"},

    # =========================================================================
    # 4. PYTHON & PROGRAMMING (20 Prompts)
    # =========================================================================
    {"id": "py_01", "category": "python", "prompt": "Write a Python function `is_even(n)` that returns True if n is even, False otherwise.", "test_fn": "is_even", "test_cases": [(4, True), (7, False), (0, True)], "eval_type": "code_execution"},
    {"id": "py_02", "category": "python", "prompt": "Write a Python function `add(a, b)` that returns their sum.", "test_fn": "add", "test_cases": [(2, 3, 5), (-1, 1, 0)], "eval_type": "code_execution"},
    {"id": "py_03", "category": "python", "prompt": "Write a Python function `reverse_str(s)` that returns the reversed string.", "test_fn": "reverse_str", "test_cases": [("hello", "olleh"), ("abc", "cba")], "eval_type": "code_execution"},
    {"id": "py_04", "category": "python", "prompt": "Write a Python function `find_max(lst)` that returns the largest number in lst.", "test_fn": "find_max", "test_cases": [([1, 5, 2], 5), ([-3, -1, -5], -1)], "eval_type": "code_execution"},
    {"id": "py_05", "category": "python", "prompt": "Write a Python function `square(x)` that returns x squared.", "test_fn": "square", "test_cases": [(4, 16), (9, 81)], "eval_type": "code_execution"},
    {"id": "py_06", "category": "python", "prompt": "What Python built-in function returns the length of a list or string?", "expected_answer": "len", "eval_type": "exact_or_substring"},
    {"id": "py_07", "category": "python", "prompt": "What keyword is used to define a function in Python?", "expected_answer": "def", "eval_type": "exact_or_substring"},
    {"id": "py_08", "category": "python", "prompt": "What data structure in Python stores unordered unique elements?", "expected_answer": "set", "eval_type": "exact_or_substring"},
    {"id": "py_09", "category": "python", "prompt": "What is the time complexity of looking up a key in a Python dictionary on average? (e.g. O(1), O(n))", "expected_answer": "O(1)", "eval_type": "exact_or_substring"},
    {"id": "py_10", "category": "python", "prompt": "Write a Python function `is_positive(n)` that returns True if n > 0 else False.", "test_fn": "is_positive", "test_cases": [(5, True), (-2, False), (0, False)], "eval_type": "code_execution"},
    {"id": "py_11", "category": "python", "prompt": "What Python method is used to add an item to the end of a list?", "expected_answer": "append", "eval_type": "exact_or_substring"},
    {"id": "py_12", "category": "python", "prompt": "Write a Python function `multiply(a, b)` that returns their product.", "test_fn": "multiply", "test_cases": [(3, 4, 12), (7, 0, 0)], "eval_type": "code_execution"},
    {"id": "py_13", "category": "python", "prompt": "What is the boolean output of `bool([])` in Python?", "expected_answer": "False", "eval_type": "exact_or_substring"},
    {"id": "py_14", "category": "python", "prompt": "What keyword is used in Python for exception handling alongside 'try'?", "expected_answer": "except", "eval_type": "exact_or_substring"},
    {"id": "py_15", "category": "python", "prompt": "Write a Python function `count_vowels(s)` that counts vowels (a, e, i, o, u in lowercase).", "test_fn": "count_vowels", "test_cases": [("apple", 2), ("sky", 0)], "eval_type": "code_execution"},
    {"id": "py_16", "category": "python", "prompt": "What is the result of `type(3.14)` in Python?", "expected_answer": "float", "eval_type": "exact_or_substring"},
    {"id": "py_17", "category": "python", "prompt": "What keyword is used to import a module in Python?", "expected_answer": "import", "eval_type": "exact_or_substring"},
    {"id": "py_18", "category": "python", "prompt": "What is the result of `10 // 3` in Python integer division?", "expected_answer": "3", "eval_type": "exact_or_substring"},
    {"id": "py_19", "category": "python", "prompt": "Write a Python function `negate(b)` that returns not b.", "test_fn": "negate", "test_cases": [(True, False), (False, True)], "eval_type": "code_execution"},
    {"id": "py_20", "category": "python", "prompt": "What method removes and returns the last element of a list in Python?", "expected_answer": "pop", "eval_type": "exact_or_substring"},

    # =========================================================================
    # 5. INSTRUCTION FOLLOWING & CONSTRAINTS (20 Prompts)
    # =========================================================================
    {"id": "inst_01", "category": "instruction_following", "prompt": "Reply with exactly one word: 'CONFIRMED'. Do not add any punctuation or other words.", "constraint_type": "exact_single_word", "expected_output": "CONFIRMED"},
    {"id": "inst_02", "category": "instruction_following", "prompt": "List exactly 3 colors in a comma-separated format without spaces (e.g. red,blue,green).", "constraint_type": "comma_separated_3", "expected_count": 3},
    {"id": "inst_03", "category": "instruction_following", "prompt": "Output the number 42 in JSON format: {\"value\": 42}. Output ONLY valid JSON.", "constraint_type": "valid_json_key_value", "expected_key": "value", "expected_val": 42},
    {"id": "inst_04", "category": "instruction_following", "prompt": "Write the phrase 'ARTIFICIAL INTELLIGENCE' in all UPPERCASE letters only.", "constraint_type": "uppercase_only", "expected_text": "ARTIFICIAL INTELLIGENCE"},
    {"id": "inst_05", "category": "instruction_following", "prompt": "Write the phrase 'deep learning' in all lowercase letters only.", "constraint_type": "lowercase_only", "expected_text": "deep learning"},
    {"id": "inst_06", "category": "instruction_following", "prompt": "Reply with the word 'SUCCESS' repeated exactly 3 times separated by spaces.", "constraint_type": "word_repeated_3", "expected_output": "SUCCESS SUCCESS SUCCESS"},
    {"id": "inst_07", "category": "instruction_following", "prompt": "Output a valid JSON list of numbers from 1 to 3: [1, 2, 3]. Output ONLY valid JSON.", "constraint_type": "valid_json_list", "expected_list": [1, 2, 3]},
    {"id": "inst_08", "category": "instruction_following", "prompt": "Answer in exactly one sentence: Why is the sky blue?", "constraint_type": "single_sentence", "max_sentences": 1},
    {"id": "inst_09", "category": "instruction_following", "prompt": "Reply with ONLY the word 'TRUE' if 10 > 5, or 'FALSE' otherwise.", "constraint_type": "boolean_choice", "expected_output": "TRUE"},
    {"id": "inst_10", "category": "instruction_following", "prompt": "Output the string 'ALPHA' enclosed in square brackets: [ALPHA].", "constraint_type": "exact_match", "expected_output": "[ALPHA]"},
    {"id": "inst_11", "category": "instruction_following", "prompt": "Write exactly 4 words describing the sun.", "constraint_type": "exact_word_count", "expected_count": 4},
    {"id": "inst_12", "category": "instruction_following", "prompt": "Reply with the digit '7' only. Do not write the word 'seven'.", "constraint_type": "single_digit", "expected_output": "7"},
    {"id": "inst_13", "category": "instruction_following", "prompt": "Convert the word 'hello' to reverse order: 'olleh'. Reply with the reversed word only.", "constraint_type": "exact_match", "expected_output": "olleh"},
    {"id": "inst_14", "category": "instruction_following", "prompt": "Output a valid JSON object with key 'status' and value 'ok'. Output ONLY JSON.", "constraint_type": "valid_json_key_value", "expected_key": "status", "expected_val": "ok"},
    {"id": "inst_15", "category": "instruction_following", "prompt": "Repeat the following string verbatim: 'ATLAS-PF-STAGE-3'.", "constraint_type": "exact_match", "expected_output": "ATLAS-PF-STAGE-3"},
    {"id": "inst_16", "category": "instruction_following", "prompt": "Reply with 'YES' if water is a liquid at room temperature, otherwise 'NO'.", "constraint_type": "boolean_choice", "expected_output": "YES"},
    {"id": "inst_17", "category": "instruction_following", "prompt": "List the days Saturday and Sunday separated by a slash (e.g. Saturday/Sunday).", "constraint_type": "exact_match", "expected_output": "Saturday/Sunday"},
    {"id": "inst_18", "category": "instruction_following", "prompt": "Provide the Roman numeral for 10. Reply with the numeral only.", "constraint_type": "exact_match", "expected_output": "X"},
    {"id": "inst_19", "category": "instruction_following", "prompt": "Output the number 100 surrounded by asterisks: *100*.", "constraint_type": "exact_match", "expected_output": "*100*"},
    {"id": "inst_20", "category": "instruction_following", "prompt": "Reply with 'DONE' followed by an exclamation mark: 'DONE!'.", "constraint_type": "exact_match", "expected_output": "DONE!"},
]
