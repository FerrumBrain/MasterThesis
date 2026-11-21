def get_prompt(el, eval_type):
    problem_description = el['problem_description']
    starter_code = el['starter_code']
    
    if eval_type == "he":
        prompt = f'Write a Python function to solve the following problem:\n\nStart of the code:\n{starter_code}'
    elif eval_type == "mbpp":
        prompt = f'Write a Python function to solve the following problem:\n\nProblem:{problem_description}\n\nStart of the code:\n{starter_code}'
    else:
        raise ValueError("Unknown evaluator type")

    prompt += f'\n\nAs answer return only function code wrapped into ```python and ```.'
    return prompt 