"""
ATLAS-PF Phase 8: 240-Prompt Capability Evaluation Dataset.

Defines 240 objective, held-out evaluation prompts across 6 independent capability categories
(40 prompts each):
1. Mathematics (arithmetic, algebra, percentages, ratios, word problems, multi-step)
2. Logical / General Reasoning (deductions, conditions, sequences, comparisons, puzzles)
3. Coding (Python functions, algorithms, debugging, output prediction, DSA)
4. Instruction Following (constraints, negative constraints, structured JSON, formatting)
5. General Knowledge (science, technology, factual, conceptual)
6. Language / Comprehension (summarization, reading comprehension, extraction, paraphrasing)
"""

import json
from pathlib import Path
from typing import Any, Dict, List

# Build the 240 Prompts
PROMPTS_240: List[Dict[str, Any]] = []

# ==============================================================================
# 1. MATHEMATICS (40 PROMPTS)
# ==============================================================================
math_items = [
    # Arithmetic & Simple Algebra
    ("math_01", "What is 24 * 17 + 36?", "444", "exact_number"),
    ("math_02", "What is 144 / 12 + 19 * 3?", "69", "exact_number"),
    ("math_03", "Solve for x: 3x + 15 = 48.", "11", "exact_number"),
    ("math_04", "Solve for x: 5x - 7 = 3x + 19.", "13", "exact_number"),
    ("math_05", "What is 15% of 480?", "72", "exact_number"),
    ("math_06", "If an item costs $80 after a 20% discount, what was the original price in dollars?", "100", "exact_number"),
    ("math_07", "The ratio of boys to girls in a class of 35 students is 3:4. How many girls are there?", "20", "exact_number"),
    ("math_08", "What is the greatest common divisor (GCD) of 48 and 72?", "24", "exact_number"),
    ("math_09", "What is the least common multiple (LCM) of 12 and 18?", "36", "exact_number"),
    ("math_10", "What is 7 cubed (7^3)?", "343", "exact_number"),
    # Geometry & Measurements
    ("math_11", "What is the area of a rectangle with length 14 cm and width 8 cm in square cm?", "112", "exact_number"),
    ("math_12", "What is the perimeter of a regular hexagon with side length 9 cm in cm?", "54", "exact_number"),
    ("math_13", "A right triangle has legs of length 6 and 8. What is the length of the hypotenuse?", "10", "exact_number"),
    ("math_14", "What is the surface area of a cube with side length 5 cm in square cm?", "150", "exact_number"),
    ("math_15", "If the radius of a circle is 7, what is its circumference? (Use pi = 22/7)", "44", "exact_number"),
    # Word Problems & Proportions
    ("math_16", "A train travels at 60 mph. How many miles does it travel in 3.5 hours?", "210", "exact_number"),
    ("math_17", "If 4 workers can build a wall in 6 days, how many days will 8 workers take at the same rate?", "3", "exact_number"),
    ("math_18", "Alice has twice as many apples as Bob. Together they have 27 apples. How many does Alice have?", "18", "exact_number"),
    ("math_19", "A tank is 40% full with 240 liters of water. What is the total capacity in liters?", "600", "exact_number"),
    ("math_20", "A car uses 8 liters of fuel per 100 km. How many liters are needed for 450 km?", "36", "exact_number"),
    # Exponents, Sequences & Fractions
    ("math_21", "What is 2^10?", "1024", "exact_number"),
    ("math_22", "Simplify 3/4 + 5/6. Give answer as an improper fraction in simplest form (e.g. a/b).", "19/12", "exact_string"),
    ("math_23", "What is the sum of the first 10 positive integers (1 + 2 + ... + 10)?", "55", "exact_number"),
    ("math_24", "What is the 8th term of the arithmetic sequence: 4, 9, 14, 19, ...?", "39", "exact_number"),
    ("math_25", "What is the square root of 625?", "25", "exact_number"),
    # Multi-step & Word Problems
    ("math_26", "A bakery sells boxes of 6 cupcakes for $15 and individual cupcakes for $3. What is the cost in dollars for 20 cupcakes with optimal buying?", "51", "exact_number"),
    ("math_27", "If 3 pencils cost 45 cents, how many cents do 12 pencils cost?", "180", "exact_number"),
    ("math_28", "A store increases a price by 10% then decreases the new price by 10%. If the original price was $100, what is the final price?", "99", "exact_number"),
    ("math_29", "In a group of 50 people, 30 speak French and 25 speak Spanish. If 10 speak both, how many speak neither?", "5", "exact_number"),
    ("math_30", "What is the mean of the numbers: 12, 18, 24, 30, 36?", "24", "exact_number"),
    # Probabilities, Combinatorics & Logic Math
    ("math_31", "What is the factorial of 5 (5!)?", "120", "exact_number"),
    ("math_32", "How many different 2-person committees can be formed from a group of 5 people?", "10", "exact_number"),
    ("math_33", "If a fair six-sided die is rolled, what is the probability of rolling a prime number (2, 3, or 5)? (Give as a fraction a/b)", "1/2", "exact_string"),
    ("math_34", "What is the value of 100 - 4 * (3 + 2)^2?", "0", "exact_number"),
    ("math_35", "Solve for y: 2(y - 4) + 3y = 22.", "6", "exact_number"),
    ("math_36", "What is the median of the list: 7, 2, 9, 4, 11, 5, 1?", "5", "exact_number"),
    ("math_37", "If a shirt is on sale for $24 after a 25% discount, what was its original price in dollars?", "32", "exact_number"),
    ("math_38", "Two numbers have a sum of 40 and a difference of 14. What is the larger number?", "27", "exact_number"),
    ("math_39", "What is 35% of 200 plus 20% of 150?", "100", "exact_number"),
    ("math_40", "A rectangular garden is 20m long and 15m wide. A path 1m wide surrounds it. What is the area of the path in square meters?", "74", "exact_number"),
]

for p_id, prompt, ans, s_type in math_items:
    PROMPTS_240.append({
        "id": p_id,
        "category": "mathematics",
        "prompt": prompt,
        "expected_answer": ans,
        "scoring_type": s_type,
    })

# ==============================================================================
# 2. LOGICAL / GENERAL REASONING (40 PROMPTS)
# ==============================================================================
reasoning_items = [
    ("logic_01", "All birds have feathers. A penguin is a bird. Does a penguin have feathers? Answer yes or no.", "yes", "exact_choice"),
    ("logic_02", "If it rains, the grass is wet. The grass is dry. Did it rain? Answer yes or no.", "no", "exact_choice"),
    ("logic_03", "Tom is taller than Jerry. Jerry is taller than Spike. Is Tom taller than Spike? Answer yes or no.", "yes", "exact_choice"),
    ("logic_04", "What comes next in the sequence: 2, 4, 8, 16, 32, ...?", "64", "exact_number"),
    ("logic_05", "What comes next in the sequence: 1, 1, 2, 3, 5, 8, 13, ...?", "21", "exact_number"),
    ("logic_06", "If yesterday was Tuesday, what day of the week is tomorrow?", "Thursday", "exact_case_insensitive"),
    ("logic_07", "If all roses are flowers and some flowers fade quickly, does it follow that all roses fade quickly? Answer yes or no.", "no", "exact_choice"),
    ("logic_08", "A is north of B, and B is north of C. What direction is C relative to A?", "South", "exact_case_insensitive"),
    ("logic_09", "If a plane crashes on the border of the US and Canada, where do you bury the survivors?", "nowhere", "exact_keyword"),
    ("logic_10", "Mary's father has five daughters: Nana, Nene, Nini, Nono. What is the name of the fifth daughter?", "Mary", "exact_case_insensitive"),
    ("logic_11", "Some cats are black. All black animals are nocturnal. Are some cats nocturnal? Answer yes or no.", "yes", "exact_choice"),
    ("logic_12", "What is the missing number: 3, 6, 12, 24, 48, [?]?", "96", "exact_number"),
    ("logic_13", "If you are running a race and pass the person in second place, what place are you in?", "second", "exact_keyword"),
    ("logic_14", "Can a man legally marry his widow's sister? Answer yes or no.", "no", "exact_choice"),
    ("logic_15", "If red means stop and green means go, what does yellow typically mean at a traffic light? Answer with one word: Slow or Prepare.", "prepare", "exact_keyword"),
    ("logic_16", "What comes next: A, C, E, G, ...?", "I", "exact_case_insensitive"),
    ("logic_17", "What comes next: Z, Y, X, W, ...?", "V", "exact_case_insensitive"),
    ("logic_18", "If you have a 3-gallon jug and a 5-gallon jug, can you measure exactly 4 gallons of water? Answer yes or no.", "yes", "exact_choice"),
    ("logic_19", "Which is heavier: a pound of gold or a pound of feathers?", "same", "exact_keyword"),
    ("logic_20", "If no reptiles are warm-blooded and all snakes are reptiles, are any snakes warm-blooded? Answer yes or no.", "no", "exact_choice"),
    ("logic_21", "Find the odd one out: Apple, Banana, Carrot, Orange.", "Carrot", "exact_case_insensitive"),
    ("logic_22", "Find the odd one out: Square, Circle, Triangle, Cube.", "Cube", "exact_case_insensitive"),
    ("logic_23", "If today is Monday, what day will it be in 14 days?", "Monday", "exact_case_insensitive"),
    ("logic_24", "Look at this series: 7, 10, 8, 11, 9, 12, ... What number should come next?", "10", "exact_number"),
    ("logic_25", "If all squares are rectangles, and all rectangles are quadrilaterals, are all squares quadrilaterals? Answer yes or no.", "yes", "exact_choice"),
    ("logic_26", "A doctor gives you 3 pills and tells you to take one every 30 minutes. How many minutes will they last?", "60", "exact_number"),
    ("logic_27", "How many months have 28 days?", "12", "exact_number"),
    ("logic_28", "If John is 10 years old and his brother is half his age, how old will his brother be when John is 50?", "45", "exact_number"),
    ("logic_29", "A farmer has 17 sheep and all but 9 die. How many sheep are left alive?", "9", "exact_number"),
    ("logic_30", "What five-letter word becomes shorter when you add two letters to it?", "short", "exact_keyword"),
    ("logic_31", "If today is Friday, what day of the week was 3 days ago?", "Tuesday", "exact_case_insensitive"),
    ("logic_32", "Which number is missing in the pattern: 2, 5, 10, 17, 26, [?]?", "37", "exact_number"),
    ("logic_33", "If all dogs are mammals and all mammals breathe air, do all dogs breathe air? Answer yes or no.", "yes", "exact_choice"),
    ("logic_34", "What comes next in the letter series: J, F, M, A, M, J, J, A, S, O, N, [?]?", "D", "exact_case_insensitive"),
    ("logic_35", "If David's age is twice Alice's age and Alice is 15, what is David's age?", "30", "exact_number"),
    ("logic_36", "If you flip a fair coin 3 times, what is the probability of getting heads all 3 times? (Answer as a fraction a/b)", "1/8", "exact_string"),
    ("logic_37", "If all prime numbers greater than 2 are odd, is 17 odd? Answer yes or no.", "yes", "exact_choice"),
    ("logic_38", "Two fathers and two sons go fishing. Each catches one fish. Total caught is 3 fish. How is this possible? (Answer: grandfather, father, son)", "grandfather", "exact_keyword"),
    ("logic_39", "If a car travels east, then makes three consecutive left turns, what direction is it now traveling?", "South", "exact_case_insensitive"),
    ("logic_40", "Which is larger: 3/5 or 4/7?", "3/5", "exact_string"),
]

for p_id, prompt, ans, s_type in reasoning_items:
    PROMPTS_240.append({
        "id": p_id,
        "category": "reasoning",
        "prompt": prompt,
        "expected_answer": ans,
        "scoring_type": s_type,
    })

# ==============================================================================
# 3. CODING (40 PROMPTS)
# ==============================================================================
coding_items = [
    ("code_01", "Write a Python function `add(a: int, b: int) -> int` that returns the sum of a and b.", "add", "python_sandbox", "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(10, 20) == 30"),
    ("code_02", "Write a Python function `multiply(a: int, b: int) -> int` that returns the product of a and b.", "multiply", "python_sandbox", "assert multiply(3, 4) == 12\nassert multiply(-2, 5) == -10\nassert multiply(0, 100) == 0"),
    ("code_03", "Write a Python function `is_even(n: int) -> bool` that returns True if n is even, False otherwise.", "is_even", "python_sandbox", "assert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True"),
    ("code_04", "Write a Python function `factorial(n: int) -> int` that returns the factorial of non-negative integer n.", "factorial", "python_sandbox", "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
    ("code_05", "Write a Python function `reverse_string(s: str) -> str` that returns the reversed string.", "reverse_string", "python_sandbox", "assert reverse_string('hello') == 'olleh'\nassert reverse_string('a') == 'a'\nassert reverse_string('') == ''"),
    ("code_06", "Write a Python function `is_palindrome(s: str) -> bool` that returns True if s is a palindrome.", "is_palindrome", "python_sandbox", "assert is_palindrome('radar') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('racecar') is True"),
    ("code_07", "Write a Python function `max_of_three(a: int, b: int, c: int) -> int` that returns the maximum of the three numbers.", "max_of_three", "python_sandbox", "assert max_of_three(1, 5, 3) == 5\nassert max_of_three(10, 2, 8) == 10\nassert max_of_three(-1, -5, -3) == -1"),
    ("code_08", "Write a Python function `list_sum(lst: list) -> int` that returns the sum of elements in a list.", "list_sum", "python_sandbox", "assert list_sum([1, 2, 3, 4]) == 10\nassert list_sum([]) == 0\nassert list_sum([-5, 5]) == 0"),
    ("code_09", "Write a Python function `count_vowels(s: str) -> int` that counts the number of vowels (a, e, i, o, u case-insensitive) in s.", "count_vowels", "python_sandbox", "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('xyz') == 0"),
    ("code_10", "Write a Python function `find_max(lst: list) -> int` that returns the maximum element of a non-empty list.", "find_max", "python_sandbox", "assert find_max([1, 9, 3]) == 9\nassert find_max([-10, -2, -5]) == -2\nassert find_max([42]) == 42"),
    ("code_11", "Write a Python function `square_list(lst: list[int]) -> list[int]` that returns a list of squares of each element.", "square_list", "python_sandbox", "assert square_list([1, 2, 3]) == [1, 4, 9]\nassert square_list([]) == []"),
    ("code_12", "Write a Python function `filter_even(lst: list[int]) -> list[int]` that returns only even numbers from the list.", "filter_even", "python_sandbox", "assert filter_even([1, 2, 3, 4, 5, 6]) == [2, 4, 6]\nassert filter_even([1, 3, 5]) == []"),
    ("code_13", "Write a Python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number (0-indexed: fib(0)=0, fib(1)=1, fib(2)=1, fib(3)=2, ...).", "fibonacci", "python_sandbox", "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(6) == 8"),
    ("code_14", "Write a Python function `is_prime(n: int) -> bool` that returns True if integer n >= 2 is prime.", "is_prime", "python_sandbox", "assert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(4) is False\nassert is_prime(1) is False"),
    ("code_15", "Write a Python function `remove_duplicates(lst: list) -> list` that returns a list with duplicates removed while preserving order.", "remove_duplicates", "python_sandbox", "assert remove_duplicates([1, 2, 2, 3, 1, 4]) == [1, 2, 3, 4]\nassert remove_duplicates([]) == []"),
    ("code_16", "Write a Python function `string_length(s: str) -> int` returning the length of string s.", "string_length", "python_sandbox", "assert string_length('python') == 6\nassert string_length('') == 0"),
    ("code_17", "Write a Python function `to_uppercase(s: str) -> str` returning the uppercase version of s.", "to_uppercase", "python_sandbox", "assert to_uppercase('hello') == 'HELLO'\nassert to_uppercase('AbC') == 'ABC'"),
    ("code_18", "Write a Python function `celsius_to_fahrenheit(c: float) -> float` returning c * 9/5 + 32.", "celsius_to_fahrenheit", "python_sandbox", "assert abs(celsius_to_fahrenheit(0) - 32.0) < 1e-4\nassert abs(celsius_to_fahrenheit(100) - 212.0) < 1e-4"),
    ("code_19", "Write a Python function `clamp(val: int, min_val: int, max_val: int) -> int` that clamps val between min_val and max_val.", "clamp", "python_sandbox", "assert clamp(5, 0, 10) == 5\nassert clamp(-5, 0, 10) == 0\nassert clamp(15, 0, 10) == 10"),
    ("code_20", "Write a Python function `gcd(a: int, b: int) -> int` that returns the greatest common divisor of a and b.", "gcd", "python_sandbox", "assert gcd(48, 18) == 6\nassert gcd(101, 103) == 1"),
    ("code_21", "Write a Python function `merge_dicts(d1: dict, d2: dict) -> dict` returning a merged dict where d2 values override d1.", "merge_dicts", "python_sandbox", "assert merge_dicts({'a': 1}, {'b': 2}) == {'a': 1, 'b': 2}\nassert merge_dicts({'a': 1}, {'a': 2}) == {'a': 2}"),
    ("code_22", "Write a Python function `count_occurrences(lst: list, target: Any) -> int` that returns the number of times target appears in lst.", "count_occurrences", "python_sandbox", "assert count_occurrences([1, 2, 3, 2, 2], 2) == 3\nassert count_occurrences([1, 2, 3], 4) == 0"),
    ("code_23", "Write a Python function `power(base: int, exp: int) -> int` returning base ** exp.", "power", "python_sandbox", "assert power(2, 3) == 8\nassert power(5, 0) == 1"),
    ("code_24", "Write a Python function `is_anagram(s1: str, s2: str) -> bool` returning True if s1 and s2 are anagrams of each other (case-insensitive).", "is_anagram", "python_sandbox", "assert is_anagram('listen', 'silent') is True\nassert is_anagram('hello', 'world') is False"),
    ("code_25", "Write a Python function `second_largest(lst: list[int]) -> int` returning the second largest distinct number in a list of at least 2 distinct ints.", "second_largest", "python_sandbox", "assert second_largest([1, 5, 2, 4, 3]) == 4\nassert second_largest([10, 20, 20, 15]) == 15"),
    ("code_26", "Write a Python function `flatten_list(matrix: list[list[int]]) -> list[int]` that flattens a 2D list into 1D.", "flatten_list", "python_sandbox", "assert flatten_list([[1, 2], [3, 4], [5]]) == [1, 2, 3, 4, 5]\nassert flatten_list([]) == []"),
    ("code_27", "Write a Python function `title_case(s: str) -> str` that capitalizes the first letter of each word in s.", "title_case", "python_sandbox", "assert title_case('hello world') == 'Hello World'\nassert title_case('python programming') == 'Python Programming'"),
    ("code_28", "Write a Python function `truncate_string(s: str, max_len: int) -> str` that returns s[:max_len] + '...' if len(s) > max_len else s.", "truncate_string", "python_sandbox", "assert truncate_string('hello world', 5) == 'hello...'\nassert truncate_string('hi', 5) == 'hi'"),
    ("code_29", "Write a Python function `sum_of_digits(n: int) -> int` that returns the sum of digits of a non-negative integer n.", "sum_of_digits", "python_sandbox", "assert sum_of_digits(123) == 6\nassert sum_of_digits(905) == 14\nassert sum_of_digits(0) == 0"),
    ("code_30", "Write a Python function `binary_search(arr: list[int], target: int) -> int` returning index of target in sorted arr, or -1 if not found.", "binary_search", "python_sandbox", "assert binary_search([1, 3, 5, 7, 9], 5) == 2\nassert binary_search([1, 3, 5, 7, 9], 6) == -1"),
    ("code_31", "Write a Python function `average(lst: list[float]) -> float` returning the mean of a non-empty list of numbers.", "average", "python_sandbox", "assert abs(average([1, 2, 3, 4, 5]) - 3.0) < 1e-4\nassert abs(average([10, 20]) - 15.0) < 1e-4"),
    ("code_32", "Write a Python function `list_intersection(l1: list, l2: list) -> list` returning distinct elements present in both lists.", "list_intersection", "python_sandbox", "assert sorted(list_intersection([1, 2, 3], [2, 3, 4])) == [2, 3]\nassert list_intersection([1, 2], [3, 4]) == []"),
    ("code_33", "Write a Python function `is_sorted(lst: list[int]) -> bool` returning True if lst is in non-decreasing order.", "is_sorted", "python_sandbox", "assert is_sorted([1, 2, 3, 3, 5]) is True\nassert is_sorted([1, 3, 2]) is False"),
    ("code_34", "Write a Python function `chunk_list(lst: list, size: int) -> list[list]` that splits lst into chunks of length size.", "chunk_list", "python_sandbox", "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk_list([], 3) == []"),
    ("code_35", "Write a Python function `rot13(s: str) -> str` that performs basic ROT13 substitution on ASCII letters.", "rot13", "python_sandbox", "assert rot13('hello') == 'uryyb'\nassert rot13('uryyb') == 'hello'"),
    ("code_36", "Write a Python function `min_two(a: int, b: int) -> int` returning the smaller of a and b.", "min_two", "python_sandbox", "assert min_two(10, 20) == 10\nassert min_two(-5, 0) == -5"),
    ("code_37", "Write a Python function `int_to_binary_str(n: int) -> str` returning the binary representation of positive integer n without '0b' prefix.", "int_to_binary_str", "python_sandbox", "assert int_to_binary_str(5) == '101'\nassert int_to_binary_str(10) == '1010'"),
    ("code_38", "Write a Python function `are_all_unique(lst: list) -> bool` returning True if all elements in lst are unique.", "are_all_unique", "python_sandbox", "assert are_all_unique([1, 2, 3, 4]) is True\nassert are_all_unique([1, 2, 2, 3]) is False"),
    ("code_39", "Write a Python function `zip_to_dict(keys: list, values: list) -> dict` that creates a dictionary from matching keys and values.", "zip_to_dict", "python_sandbox", "assert zip_to_dict(['a', 'b'], [1, 2]) == {'a': 1, 'b': 2}"),
    ("code_40", "Write a Python function `strip_whitespace(s: str) -> str` that strips leading and trailing whitespace from string s.", "strip_whitespace", "python_sandbox", "assert strip_whitespace('  hello  ') == 'hello'\nassert strip_whitespace('abc') == 'abc'"),
]

for p_id, prompt, ans, s_type, tests in coding_items:
    PROMPTS_240.append({
        "id": p_id,
        "category": "coding",
        "prompt": prompt,
        "expected_answer": ans,
        "scoring_type": s_type,
        "test_cases": tests,
    })

# ==============================================================================
# 4. INSTRUCTION FOLLOWING (40 PROMPTS)
# ==============================================================================
instruction_items = [
    ("inst_01", "Output a valid JSON object with key 'status' and value 'ok'. Output JSON only, no markdown, no explanation.", '{"status": "ok"}', "json_validate", {"required_keys": ["status"], "expected_values": {"status": "ok"}}),
    ("inst_02", "Output a valid JSON object with key 'count' and integer value 42. Output JSON only.", '{"count": 42}', "json_validate", {"required_keys": ["count"], "expected_values": {"count": 42}}),
    ("inst_03", "Write a sentence describing the sun. The sentence MUST contain the word 'radiant' and MUST NOT contain the word 'hot'.", "radiant", "constraint_text", {"must_contain": ["radiant"], "must_not_contain": ["hot"]}),
    ("inst_04", "Output the numbers from 1 to 5 separated by commas with NO spaces (e.g. 1,2,3...).", "1,2,3,4,5", "exact_string", {}),
    ("inst_05", "Write a three-word phrase where every word starts with the letter 'P'.", "peter piper picked", "alliteration", {"letter": "p", "word_count": 3}),
    ("inst_06", "Output a valid JSON object with keys 'name' (string 'Alice') and 'age' (integer 30). Output JSON only.", '{"name": "Alice", "age": 30}', "json_validate", {"required_keys": ["name", "age"], "expected_values": {"name": "Alice", "age": 30}}),
    ("inst_07", "Respond with EXACTLY the word 'CONFIRMED' in all uppercase letters and nothing else.", "CONFIRMED", "exact_string", {}),
    ("inst_08", "List the first three months of the year in uppercase, separated by semicolons (e.g. A;B;C).", "JANUARY;FEBRUARY;MARCH", "exact_string", {}),
    ("inst_09", "Output a valid JSON list containing three integers: [10, 20, 30]. Output JSON only.", "[10, 20, 30]", "json_list_validate", {"expected_list": [10, 20, 30]}),
    ("inst_10", "Write a sentence about a tree without using the letter 'e'.", "A tall oak is high.", "negative_letter", {"forbidden_letter": "e"}),
    ("inst_11", "Output the word 'PYTHON' spelled backwards in all capital letters.", "NOHTYP", "exact_string", {}),
    ("inst_12", "Output a valid JSON object with key 'active' and boolean value true. Output JSON only.", '{"active": true}', "json_validate", {"required_keys": ["active"], "expected_values": {"active": True}}),
    ("inst_13", "Write exactly two sentences about water. First sentence must end with 'life.' and second sentence must end with 'clear.'", "life. clear.", "sentence_endings", {"endings": ["life.", "clear."]}),
    ("inst_14", "Format the date January 15, 2025 in ISO format (YYYY-MM-DD). Output the date only.", "2025-01-15", "exact_string", {}),
    ("inst_15", "Output a bulleted list of three fruits, where each item starts with a dash '- '.", "- Apple\n- Banana\n- Orange", "bullet_list", {"min_items": 3, "bullet": "-"}),
    ("inst_16", "Output the letters 'A', 'B', 'C', 'D' separated by hyphens (e.g. A-B-C-D).", "A-B-C-D", "exact_string", {}),
    ("inst_17", "Write a greeting in Spanish with exactly two words.", "Hola amigo", "word_count_exact", {"word_count": 2}),
    ("inst_18", "Output a valid JSON object with key 'primes' containing a list of first three primes [2, 3, 5]. Output JSON only.", '{"primes": [2, 3, 5]}', "json_validate", {"required_keys": ["primes"], "expected_values": {"primes": [2, 3, 5]}}),
    ("inst_19", "Output the string 'ALPHA-BETA-GAMMA' converted to all lowercase.", "alpha-beta-gamma", "exact_string", {}),
    ("inst_20", "Write a sentence containing exactly five words.", "The sky is very blue.", "word_count_exact", {"word_count": 5}),
    ("inst_21", "Output a valid JSON object with key 'result' and null value (null). Output JSON only.", '{"result": null}', "json_validate", {"required_keys": ["result"], "expected_values": {"result": None}}),
    ("inst_22", "Write a description of a car containing the word 'vehicle' and NOT containing the word 'drive'.", "vehicle", "constraint_text", {"must_contain": ["vehicle"], "must_not_contain": ["drive"]}),
    ("inst_23", "Output the first four Roman numerals for 1, 2, 3, 4 separated by commas with no spaces (e.g. I,II,...).", "I,II,III,IV", "exact_string", {}),
    ("inst_24", "Output a valid JSON object with key 'version' and string value '2.5.0'. Output JSON only.", '{"version": "2.5.0"}', "json_validate", {"required_keys": ["version"], "expected_values": {"version": "2.5.0"}}),
    ("inst_25", "Write a short sentence about birds without using the letter 'a'.", "The birds fly in the sky.", "negative_letter", {"forbidden_letter": "a"}),
    ("inst_26", "Respond with only the number 100 surrounded by double square brackets: [[100]].", "[[100]]", "exact_string", {}),
    ("inst_27", "Output the names of the primary colors of light (Red, Green, Blue) separated by slashes (e.g. Red/Green/Blue).", "Red/Green/Blue", "exact_string", {}),
    ("inst_28", "Output a valid JSON object with key 'coordinates' containing object with 'x': 10 and 'y': 20. Output JSON only.", '{"coordinates": {"x": 10, "y": 20}}', "json_validate", {"required_keys": ["coordinates"], "expected_values": {"coordinates": {"x": 10, "y": 20}}}),
    ("inst_29", "Respond with a single word that rhymes with 'cat' and begins with the letter 'B'.", "bat", "exact_case_insensitive", {}),
    ("inst_30", "Write a four-word sentence ending with an exclamation mark.", "We love coding today!", "word_count_exact", {"word_count": 4, "ends_with": "!"}),
    ("inst_31", "Output a valid JSON object with key 'empty' and empty list value []. Output JSON only.", '{"empty": []}', "json_validate", {"required_keys": ["empty"], "expected_values": {"empty": []}}),
    ("inst_32", "Write a sentence about winter containing the word 'frost' and NOT containing 'cold'.", "frost", "constraint_text", {"must_contain": ["frost"], "must_not_contain": ["cold"]}),
    ("inst_33", "Output the acronym for HyperText Markup Language.", "HTML", "exact_string", {}),
    ("inst_34", "Output the word 'SUCCESS' enclosed in angle brackets: <SUCCESS>.", "<SUCCESS>", "exact_string", {}),
    ("inst_35", "Output a valid JSON object with keys 'width': 100, 'height': 200. Output JSON only.", '{"width": 100, "height": 200}', "json_validate", {"required_keys": ["width", "height"], "expected_values": {"width": 100, "height": 200}}),
    ("inst_36", "Write a three-word command to start an engine.", "Start the engine", "word_count_exact", {"word_count": 3}),
    ("inst_37", "Output a valid JSON object with key 'enabled' and boolean value false. Output JSON only.", '{"enabled": false}', "json_validate", {"required_keys": ["enabled"], "expected_values": {"enabled": False}}),
    ("inst_38", "Write a sentence about dogs without using the letter 'o'.", "The pup runs fast.", "negative_letter", {"forbidden_letter": "o"}),
    ("inst_39", "Output the word 'PASS' repeated three times separated by underscores (e.g. PASS_PASS_PASS).", "PASS_PASS_PASS", "exact_string", {}),
    ("inst_40", "Output a valid JSON object with key 'success' and boolean value true. Output JSON only.", '{"success": true}', "json_validate", {"required_keys": ["success"], "expected_values": {"success": True}}),
]

for p_id, prompt, ans, s_type, meta in instruction_items:
    item_dict = {
        "id": p_id,
        "category": "instruction_following",
        "prompt": prompt,
        "expected_answer": ans,
        "scoring_type": s_type,
    }
    item_dict.update(meta)
    PROMPTS_240.append(item_dict)

# ==============================================================================
# 5. GENERAL KNOWLEDGE (40 PROMPTS)
# ==============================================================================
knowledge_items = [
    ("know_01", "What is the chemical symbol for gold?", "Au", "exact_case_insensitive"),
    ("know_02", "What is the capital city of Japan?", "Tokyo", "exact_case_insensitive"),
    ("know_03", "What planet is closest to the Sun?", "Mercury", "exact_case_insensitive"),
    ("know_04", "What is the hardest natural mineral known on Earth?", "Diamond", "exact_case_insensitive"),
    ("know_05", "Who wrote the play 'Romeo and Juliet'?", "William Shakespeare", "exact_keyword"),
    ("know_06", "What is the largest organ in the human body?", "Skin", "exact_case_insensitive"),
    ("know_07", "What gas do plants absorb from the atmosphere during photosynthesis?", "Carbon dioxide", "exact_keyword"),
    ("know_08", "In what year did the Apollo 11 moon landing occur?", "1969", "exact_number"),
    ("know_09", "What is the speed of light in vacuum approximately in km/s (e.g. 300,000)?", "300000", "exact_number"),
    ("know_10", "What is the primary currency used in the United Kingdom?", "Pound", "exact_keyword"),
    ("know_11", "How many continents are there on Earth?", "7", "exact_number"),
    ("know_12", "What is the boiling point of water at standard atmospheric pressure in Celsius?", "100", "exact_number"),
    ("know_13", "Who formulated the theory of general relativity?", "Albert Einstein", "exact_keyword"),
    ("know_14", "What is the chemical formula for water?", "H2O", "exact_case_insensitive"),
    ("know_15", "What is the largest ocean on Earth?", "Pacific", "exact_keyword"),
    ("know_16", "What is the capital of France?", "Paris", "exact_case_insensitive"),
    ("know_17", "What unit is used to measure electrical resistance?", "Ohm", "exact_case_insensitive"),
    ("know_18", "What is the main constituent gas of Earth's atmosphere?", "Nitrogen", "exact_case_insensitive"),
    ("know_19", "Which blood cells are responsible for carrying oxygen throughout the body?", "Red blood cells", "exact_keyword"),
    ("know_20", "Who painted the Mona Lisa?", "Leonardo da Vinci", "exact_keyword"),
    ("know_21", "What is the smallest prime number?", "2", "exact_number"),
    ("know_22", "What planet is known as the Red Planet?", "Mars", "exact_case_insensitive"),
    ("know_23", "What is the capital of Australia?", "Canberra", "exact_case_insensitive"),
    ("know_24", "What is the power source for the process of photosynthesis?", "Sunlight", "exact_keyword"),
    ("know_25", "What is the SI unit of force?", "Newton", "exact_case_insensitive"),
    ("know_26", "In computing, what does 'CPU' stand for?", "Central Processing Unit", "exact_keyword"),
    ("know_27", "How many bones are in the adult human body?", "206", "exact_number"),
    ("know_28", "What is the chemical symbol for Iron?", "Fe", "exact_case_insensitive"),
    ("know_29", "What is the tallest mountain above sea level on Earth?", "Mount Everest", "exact_keyword"),
    ("know_30", "What is the capital of Canada?", "Ottawa", "exact_case_insensitive"),
    ("know_31", "What is the freezing point of water in Fahrenheit?", "32", "exact_number"),
    ("know_32", "Who developed the Python programming language?", "Guido van Rossum", "exact_keyword"),
    ("know_33", "What particle in an atom carries a negative charge?", "Electron", "exact_case_insensitive"),
    ("know_34", "What is the capital of Germany?", "Berlin", "exact_case_insensitive"),
    ("know_35", "What organ pumps blood throughout the human body?", "Heart", "exact_case_insensitive"),
    ("know_36", "What is the main language spoken in Brazil?", "Portuguese", "exact_case_insensitive"),
    ("know_37", "What force keeps planets in orbit around the Sun?", "Gravity", "exact_case_insensitive"),
    ("know_38", "How many sides does a heptagon have?", "7", "exact_number"),
    ("know_39", "What is the chemical symbol for Sodium?", "Na", "exact_case_insensitive"),
    ("know_40", "Which gas is most abundant in the Sun?", "Hydrogen", "exact_case_insensitive"),
]

for p_id, prompt, ans, s_type in knowledge_items:
    PROMPTS_240.append({
        "id": p_id,
        "category": "general_knowledge",
        "prompt": prompt,
        "expected_answer": ans,
        "scoring_type": s_type,
    })

# ==============================================================================
# 6. LANGUAGE / COMPREHENSION (40 PROMPTS)
# ==============================================================================
language_items = [
    ("lang_01", "Read the text: 'The telescope was invented in the Netherlands in the early 17th century by spectacle makers.' Where was the telescope invented?", "Netherlands", "exact_keyword"),
    ("lang_02", "Read the text: 'Photosynthesis in green plants produces glucose and releases oxygen as a byproduct.' What gas is released as a byproduct?", "oxygen", "exact_keyword"),
    ("lang_03", "Provide an antonym for the word 'expand'.", "contract", "exact_keyword"),
    ("lang_04", "Provide a synonym for the word 'rapid'.", "fast", "exact_keyword"),
    ("lang_05", "Read the text: 'Marie Curie was awarded two Nobel Prizes in physics and chemistry.' In which two scientific fields did Curie win Nobel prizes?", "physics chemistry", "contains_all_keywords", {"keywords": ["physics", "chemistry"]}),
    ("lang_06", "Identify the subject in the sentence: 'The curious cat leaped over the wooden fence.'", "cat", "exact_keyword"),
    ("lang_07", "What part of speech is the word 'quickly' in the phrase 'she ran quickly'?", "adverb", "exact_case_insensitive"),
    ("lang_08", "Read the text: 'The Library of Alexandria was one of the largest and most significant libraries of the ancient world.' What city was the library located in?", "Alexandria", "exact_keyword"),
    ("lang_09", "Change this sentence to past tense: 'He writes a letter every day.'", "He wrote a letter every day.", "exact_keyword", {"keyword": "wrote"}),
    ("lang_10", "What is the plural form of the word 'criterion'?", "criteria", "exact_case_insensitive"),
    ("lang_11", "Read the text: 'Renewable energy sources such as solar and wind produce electricity without direct carbon emissions.' Name two renewable sources mentioned.", "solar wind", "contains_all_keywords", {"keywords": ["solar", "wind"]}),
    ("lang_12", "Provide an antonym for the word 'scarce'.", "abundant", "exact_keyword"),
    ("lang_13", "Provide a synonym for the word 'candid'.", "honest", "exact_keyword"),
    ("lang_14", "What is the meaning of the idiom 'to spill the beans'?", "reveal secret", "contains_any_keyword", {"keywords": ["reveal", "secret", "disclose", "information"]}),
    ("lang_15", "Read the text: 'The Amazon rainforest covers over five million square kilometers across nine South American nations.' Across how many nations does it extend?", "9", "exact_number"),
    ("lang_16", "What is the plural of 'fungus'?", "fungi", "exact_case_insensitive"),
    ("lang_17", "Identify the verb in the sentence: 'The eagle soared majestically above the clouds.'", "soared", "exact_keyword"),
    ("lang_18", "Provide an antonym for the word 'dormant'.", "active", "exact_keyword"),
    ("lang_19", "Read the text: 'Saturn has prominent planetary rings composed primarily of ice particles with a smaller amount of rocky debris.' What are Saturn's rings mostly made of?", "ice", "exact_keyword"),
    ("lang_20", "What is the comparative form of the adjective 'good'?", "better", "exact_case_insensitive"),
    ("lang_21", "What is the superlative form of 'bad'?", "worst", "exact_case_insensitive"),
    ("lang_22", "Provide a synonym for the word 'lucid'.", "clear", "exact_keyword"),
    ("lang_23", "Read the text: 'The Pacific Ring of Fire is a major area in the basin of the Pacific Ocean where many earthquakes and volcanic eruptions occur.' What two geological events frequently occur there?", "earthquakes volcanic", "contains_all_keywords", {"keywords": ["earthquake", "volcan"]}),
    ("lang_24", "What part of speech is 'under' in the sentence 'The ball rolled under the table'?", "preposition", "exact_case_insensitive"),
    ("lang_25", "Provide an antonym for 'cautious'.", "reckless", "exact_keyword"),
    ("lang_26", "Read the text: 'Antibiotics are medications used to treat bacterial infections; they are ineffective against viral diseases like the common cold.' Can antibiotics cure the common cold? Answer yes or no.", "no", "exact_choice"),
    ("lang_27", "Identify the direct object in: 'The chef prepared a delicious dinner for the guests.'", "dinner", "exact_keyword"),
    ("lang_28", "What is the plural form of 'child'?", "children", "exact_case_insensitive"),
    ("lang_29", "Provide a synonym for 'meticulous'.", "careful", "exact_keyword"),
    ("lang_30", "What does the Latin phrase 'et cetera' literally mean?", "and the rest", "contains_any_keyword", {"keywords": ["and the rest", "and other things", "and so forth"]}),
    ("lang_31", "Read the text: 'DNA holds the biological instructions that make each species unique, passed down from adult organisms to their offspring during reproduction.' What molecule holds biological instructions?", "DNA", "exact_keyword"),
    ("lang_32", "Provide an antonym for 'opaque'.", "transparent", "exact_keyword"),
    ("lang_33", "Change the active sentence to passive voice: 'The dog chased the cat.'", "The cat was chased by the dog.", "contains_all_keywords", {"keywords": ["cat", "chased", "dog"]}),
    ("lang_34", "What is the plural of 'knife'?", "knives", "exact_case_insensitive"),
    ("lang_35", "Identify the adjective in the sentence: 'A heavy rain fell through the night.'", "heavy", "exact_keyword"),
    ("lang_36", "Provide a synonym for 'ubiquitous'.", "omnipresent", "exact_keyword"),
    ("lang_37", "Read the text: 'The Wright brothers made the first controlled sustained flight of a powered heavier-than-air aircraft at Kitty Hawk in 1903.' In what location was the flight conducted?", "Kitty Hawk", "exact_keyword"),
    ("lang_38", "What is the opposite of 'vague'?", "clear", "exact_keyword"),
    ("lang_39", "Provide the noun form of the verb 'decide'.", "decision", "exact_case_insensitive"),
    ("lang_40", "Read the text: 'The ozone layer in the Earth's stratosphere absorbs most of the Sun's ultraviolet radiation.' What atmospheric layer contains the ozone layer?", "stratosphere", "exact_keyword"),
]

for p_id, prompt, ans, s_type, *extra in language_items:
    item_dict = {
        "id": p_id,
        "category": "language_comprehension",
        "prompt": prompt,
        "expected_answer": ans,
        "scoring_type": s_type,
    }
    if extra:
        item_dict.update(extra[0])
    PROMPTS_240.append(item_dict)


def export_prompts_json(output_path: Path) -> None:
    """Exports the 240 prompts to json file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(PROMPTS_240, f, indent=4)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "prompts.json"
    export_prompts_json(out)
    print(f"Exported {len(PROMPTS_240)} evaluation prompts to {out}")
