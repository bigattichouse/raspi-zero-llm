# Answers that differ: cull0.6 against exact

## 5. How do I reverse a string in Python?

**exact:** ```python
def reverse_string(input_string):
  """
  Reverses a string.

  Args:
    input_string: The string to be reversed.

  Returns:
    The reversed string.
  """
  return input_string[::-1]  # Uses slicing

**cull0.6:** ```python
def reverse_string(input_string):
  """
  Reverses a string.

  Args:
    input_string: The string to be reversed.

  Returns:
    The reversed string.
  """
  return input_string.zfill(len(input

