"""
Disable jaxtyped and typechecked decorators to avoid compatibility issues.
This must be imported before any modules using these decorators are imported.
"""

import jaxtyping
import typeguard

# Replace the jaxtyped decorator with a no-op
def no_op_jaxtyped(*args, **kwargs):
    """No-op replacement for @jaxtyped decorator"""
    def decorator(func):
        return func
    if len(args) == 1 and callable(args[0]):
        return args[0]
    return decorator

# Replace the typechecked decorator with a no-op
def no_op_typechecked(*args, **kwargs):
    """No-op replacement for @typechecked decorator"""
    def decorator(func):
        return func
    if len(args) == 1 and callable(args[0]):
        return args[0]
    return decorator

jaxtyping.jaxtyped = no_op_jaxtyped
typeguard.typechecked = no_op_typechecked
