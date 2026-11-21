# Runtime data types

Let’s imagine we have code function: 

```py
def maximum_Sum(list1):
    """
    This function finds the maximum sum of elements of a list in a list of lists.
    
    Parameters:
    list1 (list): A list of lists containing integers.
    
    Returns:
    int: The maximum sum of elements of a list in the list of lists.
    """
    # Initialize max_sum as negative infinity
    max_sum = float('-inf')
    
    # Iterate over each sublist in the list of lists
    for sublist in list1:
        # Calculate the sum of the current sublist
        sublist_sum = sum(sublist)
        
        # Update max_sum if the current sublist sum is greater
        max_sum = max(max_sum, sublist_sum)
    
    # Return the maximum sum found
    return max_sum
```

We have different types of traces (runtime data we collect): 

- **Lines**: trace of useful (condition, operation, loop) lines in the execution order 

```
# Step:  executing line 60:
>>> max_sum = float('-inf')

# Step:  executing line 63:
>>> for sublist in list1:

# Step:  executing line 65:
>>> sublist_sum = sum(sublist)

# Step:  executing line 68:
>>> max_sum = max(max_sum, sublist_sum)

# Step:  executing line 63:
>>> for sublist in list1:

# Step:  executing line 65:
>>> sublist_sum = sum(sublist)
...
```

- **Lines with context**: same as lines, but now we also provide surrounding context to each line (2 non-empty lines before and 2 after)

```
# Code context:
  # Line 59:     # Initialize max_sum as negative infinity
  # Line 60:     max_sum = float('-inf')
  # Line 62:     # Iterate over each sublist in the list of lists
  # Line 63:     for sublist in list1:

# Step:  executing line 60:
>>> max_sum = float('-inf')

# Code context:
  # Line 62:     # Iterate over each sublist in the list of lists
  # Line 63:     for sublist in list1:
  # Line 65:         sublist_sum = sum(sublist)
  # Line 66:         

# Step:  executing line 63:
>>> for sublist in list1:
...
```

- **Function calls**: information about calls of different functions (with time of its executions) 

```
# Function maximum_Sum called
# Return from maximum_Sum (took 0.000057s): 33
```

- **Exceptions:** information about all exceptions if there are any. In our case we get empty string (no exceptions while execution, so we take other sample as example)

```
# Uncaught exception:
Traceback (most recent call last):
  File "/Users/Anton.Shapkin/Desktop/runtime/tracer/code.py", line 72, in <module>
    assert is_woodall(383) == True
           ^^^^^^^^^^^^^^^^^^^^^^^
AssertionError
```

- **All w/o context**: collect everything above (without lines context) and adding also history of variable values and types

```
# Step: maximum_Sum executing line 60:
>>> max_sum = float('-inf')
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (float) = -inf

# Step: maximum_Sum executing line 63:
>>> for sublist in list1:
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (float) = -inf
  sublist (list) = [1, 2, 3]

# Step: maximum_Sum executing line 65:
>>> sublist_sum = sum(sublist)
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (float) = -inf
  sublist (list) = [1, 2, 3]
  sublist_sum (int) = 6

# Step: maximum_Sum executing line 68:
>>> max_sum = max(max_sum, sublist_sum)
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (int) = 6
  sublist (list) = [1, 2, 3]
  sublist_sum (int) = 6

```

- **All**: collect everything above (with lines context) and adding also history of variable values and types

```
# Step: maximum_Sum executing line 60:
>>> max_sum = float('-inf')
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (float) = -inf

# Code context:
  # Line 62:     # Iterate over each sublist in the list of lists
  # Line 63:     for sublist in list1:
  # Line 65:         sublist_sum = sum(sublist)
  # Line 66:         

# Step: maximum_Sum executing line 63:
>>> for sublist in list1:
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (float) = -inf
  sublist (list) = [1, 2, 3]

# Code context:
  # Line 64:         # Calculate the sum of the current sublist
  # Line 65:         sublist_sum = sum(sublist)
  # Line 67:         # Update max_sum if the current sublist sum is greater
  # Line 68:         max_sum = max(max_sum, sublist_sum)

# Step: maximum_Sum executing line 65:
>>> sublist_sum = sum(sublist)
  list1 (list) = [[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
  max_sum (float) = -inf
  sublist (list) = [1, 2, 3]
  sublist_sum (int) = 6
```

# Prompt based approach

First of all, we want to check if runtime data can be useful without any fine-tuning. To do that we suggest prompt-based approach in code generation task: we first generate solution, then get its runtime data (to do that we generate 1 simple assert test and run our code on this test), then we provide the same model generated code, runtime data and check if quality will change. 

## Prompts

**Base prompt:**

````
Write a Python function to solve the following problem:Problem: {problem_description}Start of the code:{imports of there any + function_signature}As answer return only function code wrapped into ```python and ```.
````

   
**Runtime trace prompt:**

````
I want write a Python function to solve the following problem:Problem: {problem_description}I wrote following code (maybe correct or not correct):
{generated_code_from_previous_step}

Here is execution trace of the code on a simple test (single assert test):

Trace:
{trace}

Given a problem, code and its runtime data, write correct code (fix errors if there are any errors) to solve the problem. As answer return only function code wrapped into ```python and ```.
````

Here we cut the length of trace up to 3000 tokens.

## MBPP

|  | Generate | Baseline Regen | All | All w/o context | Exceptions | Functions calls | Lines | Lines with context |
| :---- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Llama3.1-8b | **32.80** | 17.00 | 26.80 | 28.00 | 27.80 | 26.80 | 22.80 | 22.60 |
| Llama3.1-70b | **53.00** | 38.80 | 44.60 | 45.20 | 46.60 | 42.60 | 37.20 | 38.60 |
| Qwen2.5-7b | **51.60** | 47.40 | 50.20  | 49.80  | 47.20  | 49.00  | 46.80 | 46.80  |
| Qwen2.5-72b | 60.80 | 58.60 | 61.2 | **62.60** | 61.20 | 58.40 | 58.00 | 58.40 |

Table 1\. MBPP results.

As we can see, runtime data is not so helpful \- it mostly spoils model predictions. But does everything so bad? To check it, let’s dive deeper and look how predictions changed: 

### Confusion matrices

**All w/o context:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 96 | 68 |  | 186 | 79 |
| Negative (raw) | 44 | 292 |  | 40 | 195 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 237 | 21 |  | 294 | 10 |
| Negative (raw) | 12 | 230 |  | 19 | 177 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

**Exceptions:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 95 | 69 |  | 181 | 84 |
| Negative (raw) | 44 | 292 |  | 52 | 183 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 220 | 38 |  | 277 | 27 |
| Negative (raw) | 16 | 226 |  | 29 | 167 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

**Lines:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 83 | 81 |  | 182 | 83 |
| Negative (raw) | 31 | 305 |  | 4 | 231 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 228 | 30 |  | 286 | 18 |
| Negative (raw) | 6 | 236 |  | 4 | 192 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

**Function calls:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 102 | 62 |  | 200 | 65 |
| Negative (raw) | 32 | 304 |  | 13 | 222 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 232 | 26 |  | 283 | 21 |
| Negative (raw) | 13 | 229 |  | 9 | 187 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

### Results

As we can see – overall runtime data is useful only for Qwen2.5-72b and gives 1.5% increase in pass@1. When we look at confusion matrixes, we see: 

1. Llama models have much more variance than Qwen2.5. Llama usually tries to rewrite solution so metrics become even worse than earlier (without runtime trace) 

2. Lines and function calls runtime data is useless, because the Negative \-\> Positive rate is very low. Exceptions give the most impact on the increasing quality using runtime trace. 

3. If we forget about Positive \-\> Negative scenarios (for example, we know that solution is not correct), than we have quite good improvements:   
   

|  | Negative \-\> Positive | Negative All | Improve rate |
| :---- | ----- | ----- | ----- |
| Llama3.1-8b | 44 | 336 | 13.09% |
| Llama3.1-70b | 40 | 235 | 17.02% |
| Qwen2.5-7b | 12 | 242 | 4.95% |
| Qwen2.5-72b | 19 | 196 | 9.69% |

   

Let’s compare with baseline (regenerate without runtime): 

|  | Negative \-\> Positive | Negative All | Improve rate |
| :---- | ----- | ----- | ----- |
| Llama3.1-8b | 15 | 317 | 4.73% |
| Llama3.1-70b | 6 | 225 | 2.66% |
| Qwen2.5-7b | 9 | 242 | 3.71% |
| Qwen2.5-72b | 5 | 198 | 2.52% |

## HumanEval Plus

|  | Generate | Baseline Regen | All | All w/o context | Exceptions | Functions calls | Lines | Lines with context |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b | 53.05 | 43.90 | **61.58** | 61.58 | 51.82 | 54.26 | 55.48 | 54.87 |
| Llama3.1-70b | 67.07 | 60.97 | **67.68** | 62.19 | 56.70 | 60.97 | 54.87 | 61.58 |
| Qwen2.5-7b | 80.49 | 81.7 | **82.31** | 81.09 | 81.09 | 81.70 | 79.87 | 80.48 |
| Qwen2.5-72b | **79.88** | 79.88 | 77.43 | 76.82 | 73.17 | 79.26 | 78.65 | 78.65 |

Table 2\. HumanEvalPlus results. 

In contrast to MBPP, on HumanEval runtime data is very useful and improves quality even for large models. Moreover, even Function calls info may be very useful. While exceptions are not so helpful. Let’s take a look at confusion matrices. 

### 

### Confusion matrices

**All w/o context:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 79 | 8 |  | 83 | 27 |
| Negative (raw) | 22 | 55 |  | 19 | 35 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 129 | 3 |  | 121 | 10 |
| Negative (raw) | 4 | 28 |  | 5 | 28 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

**Exceptions:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 63 | 24 |  | 81 | 29 |
| Negative (raw) | 22 | 55 |  | 12 | 42 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 128 | 4 |  | 115 | 16 |
| Negative (raw) | 5 | 27 |  | 5 | 28 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

**Lines:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 71 | 16 |  | 80 | 30 |
| Negative (raw) | 20 | 57 |  | 10 | 44 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 127 | 5 |  | 124 | 7 |
| Negative (raw) | 4 | 28 |  | 5 | 28 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

**Function calls:**

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 67 | 20 |  | 91 | 19 |
| Negative (raw) | 22 | 55 |  | 9 | 45 |

                                               Llama3.1-8b                                                     Llama3.1-70b

|  | Positive (trace) | Negative (trace) |  | Positive (trace) | Negative (trace) |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Positive (raw) | 129 | 3 |  | 124 | 7 |
| Negative (raw) | 5 | 27 |  | 6 | 27 |

                                                Qwen2.5-7b                                                   Qwen2.5-72b

### Results

As we can see – overall runtime data is useful for most of the models on HumanEval Plus and can increase pass@1 from 53.05 up to 61.58. When we look at confusion matrixes, we see: 

1. Runtime data is not as helpful to Qwen2.5, as for Llama3.1 in that case.   
2. All types of runtime data is important on HumanEval  
3. We can fix up to 35% of wrong solutions, which is very cool\!  
   

|  | Negative \-\> Positive | Negative All | Improve rate |
| :---- | ----- | ----- | ----- |
| Llama3.1-8b | 22 | 77 | 28.57% |
| Llama3.1-70b | 19 | 54 | 35.18% |
| Qwen2.5-7b | 4 | 32 | 12.50% |
| Qwen2.5-72b | 5 | 33 | 15.15% |

   

Let’s compare with baseline (regenerate without runtime): 

|  | Negative \-\> Positive | Negative All | Improve rate |
| :---- | ----- | ----- | ----- |
| Llama3.1-8b | 23 | 83 | 27.71% |
| Llama3.1-70b | 8 | 48 | 16.66% |
| Qwen2.5-7b | 5 | 32 | 15.62% |
| Qwen2.5-72b | 4 | 33 | 12.12% |

## Prompt result

Using runtime data in prompt based approaches may be very useful. If we know that solution is wrong – giving model runtime data improves the quality at least for 5% and up to 35.18% on different benchmarks for different models. I see a big potential in using this kind of data. Next step is to “teach” models using such data via fine-tuning techniques. 

# Finetune approach

## Iteration 1

Here we try to finetune model on traces. We finetune 3 models: 

- Baseline model (trained on Python exercises task)   
- Regen baseline model (trained on fixing code of base model to “correct” one)   
- Runtime model (like regen, but with runtime info) 

Runtime models we finetune only on traces ALL\_WO\_CONTEXT  
In eval we want to see at improvements both with base model (without finetuning) and baseline model (finetuned just on tasks) 

### MBPP

|  | pass@1 | Improvement rate | Positives Both | Negatives Both |
| :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b base | 44.60 | \- |  |  |
| Llama3.1-8b baseline | 42.60 | \- |  |  |
| Llama3.1-8b Base \-\> regen | 22.00 | 9.05% | 84 | 287 |
| Llama3.1-8b Baseline \-\> regen | 21.40 | 4.87% | 93 | 287 |
| Llama3.1-8b Base \-\> runtime | 22.80 | **9.75%** | 86 | 287 |
| Llama3.1-8b Baseline \-\> runtime | 22.40 | 5.92% | 95 | 287 |

Table 3\. MBPP results. Llama3.1

|  | pass@1 | Improvement rate | Positives Both | Negatives Both |
| :---- | :---- | :---- | :---- | :---- |
| DS-Coder6.7b base | 46.00 | \- |  |  |
| DS-Coder6.7b baseline | 47.20 | \- |  |  |
| DS-Coder6.7b Base \-\> regen | 42.40 | 10.22% | 185 | 264 |
| DS-Coder6.7b Baseline \-\> regen | 40.80 | 2.27% | 198 | 264 |
| DS-Coder6.7b Base \-\> runtime | 46.00 | **12.87%** | 196 | 264 |
| DS-Coder6.7b Baseline \-\> runtime | 45.20 | 4.16% | 215 | 264 |

Table 4\. MBPP results. DeepSeek6.7b

### 

### HumanEval Plus

|  | pass@1 | Improvement rate | Positives Both | Negatives Both |
| :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b base | 64.63 | \- |  |  |
| Llama3.1-8b baseline | 56.09 | \- |  |  |
| Llama3.1-8b Base \-\> regen | 60.36 | **15.51%** | 90 | 58 |
| Llama3.1-8b Baseline \-\> regen | 60.97 | 19.44% | 86 | 72 |
| Llama3.1-8b Base \-\> runtime | 63.41 | 13.79% | 96 | 58 |
| Llama3.1-8b Baseline \-\> runtime | 58.53 | 12.5% | 87 | 72 |

Table 5\. HumanEvalPlus results. Llama3.1-8b 

|  | pass@1 | Improvement rate | Positives Both | Negatives Both |
| :---- | :---- | :---- | :---- | :---- |
| DS-Coder6.7b base | 70.12 | \- |  |  |
| DS-Coder6.7b baseline | 68.90 | \- |  |  |
| DS-Coder6.7b Base \-\> regen | 71.34 | 14.28% | 110 | 49 |
| DS-Coder6.7b Baseline \-\> regen | 70.12 | 3.92% | 113 | 51 |
| DS-Coder6.7b Base \-\> runtime | 67.07 | **16.32%** | 102 | 49 |
| DS-Coder6.7b Baseline \-\> runtime | 69.51 | 3.92% | 112 | 51 |

Table 6\. HumanEvalPlus results. DeepSeek6.7b

### Distribution of errors

During manual inspection of errors, we found out that model likes to change names of the functions. To check that we decided take a look at distribution of errors: 

|  | NameError | AssertionError | TypeError | ServerError | AttributeError |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b base | 24 | 219 | 24 | 1 | 2 |
| Llama3.1-8b baseline | 19 | 234 | 21 | 1 | 0 |
| Llama3.1-8b Base \-\> regen | 249 | 117 | 20 | 1 | 0 |
| Llama3.1-8b Baseline \-\> regen | 258 | 100 | 25 | 1 | 0 |
| Llama3.1-8b Base \-\> runtime | 253 | 106 | 20 | 1 | 0 |
| Llama3.1-8b Baseline \-\> runtime | 251 | 103 | 19 | 1 | 0 |

Table 7\. Distribution of errors on MBPP for Llama3.1-8b

|  | NameError | AssertionError | TypeError | ServerError | AttributeError |
| :---- | :---- | :---- | :---- | :---- | :---- |
| DeepSeek6.7b base | 31 | 196 | 36 | 1 | 0 |
| DeepSeek6.7b baseline | 19 | 214 | 20 | 1 | 1 |
| DeepSeek6.7b Base \-\> regen | 69 | 170 | 39 | 1 | 0 |
| DeepSeek6.7b Baseline \-\> regen | 65 | 181 | 38 | 1 | 1 |
| DeepSeek6.7b Base \-\> runtime | 42 | 181 | 32 | 1 | 0 |
| DeepSeek6.7b Baseline \-\> runtime | 35 | 197 | 26 | 1 | 1 |

Table 8\. Distribution of errors on MBPP for DeepSeek6.7b

### Results

I think dataset bad 

### Fixing errors

As we can see, most of the errors for Llama3.1-8b model are caused by NameError. This means that model prefers to rename functions it should generate. To improve this, let’s add to user prompt that code should start with function signature. 

After that model starts working ok on MBPP and doesn’t change name of function: 

|  | pass@1 | Improvement rate | Positives Both (Pos \-\> Pos) | Negatives Both (Neg \-\> Neg) |
| :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b base | 44.40 | \- |  |  |
| Llama3.1-8b baseline | 42.40 | \- |  |  |
| Llama3.1-8b Base \-\> regen | 46.20 | 8.27% | 208 | 278 |
| Llama3.1-8b Baseline \-\> regen | 42.40 | 5.90% | 195 | 288 |
| Llama3.1-8b Base \-\> runtime | 46.60 | **11.51%** | 201 | 278 |
| Llama3.1-8b Baseline \-\> runtime | 45.00 | 8.68% | 200 | 288 |

Table 10\. MBPP results. Llama3.1

## Iteration 2

Now it is hard to make any conclusions based on the result, since the dataset has questionable quality. Even the baseline gets worse, so the main aim of the second iteration \- make the dataset better. To do that we regenerated dataset using Qwen32b model with following prompt: 

````
I have a code task (task in function description and its solution in code):{task_and_code}The problem is that task is not hard enough. Let's analyze task step-by-step, rewrite task making it much harder (to do that let's first discuss how we can make it harder) and write the solution for that hard task. Put the the new task (and solution) as code wrapped into ```python and ```. Comment only hard blocks of code (do not comment every line). Do not change the function name. Do not write example usage of the function. In code block return only new function itself.
````

After that functions and tasks become more interesting: 

**Before:** 

```py
def calculate_average_price(prices):
    """
    Calculate the average price of a list of fashion items.

    Args:
    prices (list): A list of prices of fashion items.

    Returns:
    float: The average price of the fashion items.
    """
    if not prices:
        return 0.0
    return sum(prices) / len(prices)
```

**After:** 

```py
def calculate_average_price(prices):
    """
    Calculate the average price of a list of fashion items, but with additional constraints:
    1. The function should handle empty lists and return 0.
    2. The function should ignore any negative prices.
    3. The function should handle prices that are not integers or floats by skipping them.
    4. The function should use a generator expression to filter and sum the valid prices.
    5. The function should use a try-except block to handle any potential exceptions during the summation.

    Args:
    prices (list): A list of prices of fashion items.

    Returns:
    float: The average price of the fashion items.
    """
    try:
        valid_prices = (price for price in prices if isinstance(price, (int, float)) and price >= 0)
        total_price = sum(valid_prices)
        return total_price / len(prices) if prices else 0
    except ZeroDivisionError:
        return 0
    except Exception as e:
        print(f"An error occurred: {e}")
        return 0
```

### MBPP

|  | pass@1 | Improvement rate | Neg \-\> Pos | Negatives All |
| :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b base | 44.60 | \- |  |  |
| Llama3.1-8b baseline | 42.00 |  |  |  |
| Llama3.1-8b Base \-\> regen | 44.00 | 10.46% | 29 | 277 |
| Llama3.1-8b Baseline \-\> regen | 43.00 | 7.24% | 21 | 290 |
| Llama3.1-8b Base \-\> runtime | 45.60 | **12.63%** | 35 | 277 |
| Llama3.1-8b Baseline \-\> runtime | 44.60 | 9.31% | 27 | 290 |
| Base (Base \-\> regen) | 42.40 | 2.52% | 7 | 277 |
| Base (Baseline \-\> regen) | 40.40 | 3.44% | 10 | 290 |
| Base (Base \-\> runtime) | 47.40 | 9.02% | 25 | 277 |
| Base (Baseline \-\> runtime) | 44.60 | 7.24% | 21 | 290 |

Table 11\. MBPP results. Llama3.1

### HumanEval Plus

|  | pass@1 | Improvement rate | Neg \-\> Pos | Negatives All |
| :---- | :---- | :---- | :---- | :---- |
| Llama3.1-8b base | 64.63 | \- |  |  |
| Llama3.1-8b baseline | 65.24 | \- |  |  |
| Llama3.1-8b Base \-\> regen | 65.24 | **20.68%** | 12 | 58 |
| Llama3.1-8b Baseline \-\> regen | 65.24 | 14.03% | 8 | 57 |
| Llama3.1-8b Base \-\> runtime | 66.46 | **24.13%** | 14 | 58 |
| Llama3.1-8b Baseline \-\> runtime | 63.41 | 10.52% | 6 | 57 |
| Base (Base \-\> regen) | 61.58 | 12.06% | 7 | 58 |
| Base (Baseline \-\> regen) | 62.80 | 7.01% | 4 | 57 |
| Base (Base \-\> runtime) | 61.58 | 12.06% | 7 | 58 |
| Base (Baseline \-\> runtime) | 56.70 | 7.01% | 4 | 57 |

Table 12\. HumanEvalPlus results. Llama3.1-8b 

# Technical details

Code repo: [https://github.com/JetBrains-Research/code-modeling-core/tree/main/AntonShapkin/runtime/python](https://github.com/JetBrains-Research/code-modeling-core/tree/main/AntonShapkin/runtime/python)

How to launch: [https://github.com/JetBrains-Research/code-modeling-core/blob/main/AntonShapkin/runtime/python/README.md](https://github.com/JetBrains-Research/code-modeling-core/blob/main/AntonShapkin/runtime/python/README.md)

For training we used Kotlin Core SFT pipeline with configs: [https://github.com/JetBrains-Research/code-modeling-core/tree/main/kotlin-initiative/libs/kotlin\_core/configs/runtime](https://github.com/JetBrains-Research/code-modeling-core/tree/main/kotlin-initiative/libs/kotlin_core/configs/runtime)

**WandB links to finetuned models:**  

Iter 1:

[Llama Model with runtime](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/2zowuh3g)   
[Llama Model finetuned just on tasks](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/74bucl0p)  
[Llama Model regen](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/yo06uu8y) 

[DS13 Model with runtime](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/6u9rqrqu)  
[DS13 Model finetuned just on tasks](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/uj4kmt6o?nw=nwuserantonshapkin)   
[DS13 Model regen](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/uj4kmt6o?nw=nwuserantonshapkin)

[DS7 Model with runtime](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/977jmmcx)  
[DS7 Model finetuned just on tasks](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/doyfwn28)   
[DS7 Model regen](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/uj3zwrqj)

Iter 2: 

[Llama Model finetuned just on tasks](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/ifheks7b)  
[Llama Model Regen](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/42ijoitv)  
[Llama Model with runtime](https://jetbrains.wandb.io/machine-learning-methods-in-software-engineering/kotlin_init/runs/jy3h6ij7)

**Checkpoint to models of 2nd iter:** /s3/Anton.Shapkin/Projects/runtime\_models/  
**Path to dataset for finetunening:** /s3/Anton.Shapkin/Projects/runtime\_datasets/

Code to read dataset: 

```py
from datasets import load_dataset, Dataset
dataset = Dataset.from_json(path_to_file)
```

