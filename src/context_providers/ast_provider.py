import ast
import json

from datasets import load_from_disk
from configs.ast_config.ast_config import ASTConfig


class ASTContextProvider:
    def __init__(self, config: ASTConfig):
        self.config = config

    def extract_ast_from_code(self, code):
        """
        Extract the AST from a code string.

        This method parses the code and returns the AST in the specified format,
        along with statistics about the AST. The AST can be compressed using
        various strategies specified in the configuration.

        Args:
            code: A string containing the code to parse

        Returns:
            A tuple of (ast_data, ast_statistics)
        """
        parsed_ast = ast.parse(code)
        ast_dict = self._compress_ast(parsed_ast)
        ast_statistics = self._calculate_ast_statistics(ast_dict)

        match self.config.ast_format:
            case "string":
                return str(ast_dict), ast_statistics
            case "json":
                return json.dumps(ast_dict), ast_statistics
            case "markdown":
                return self._ast_to_markdown(ast_dict), ast_statistics
            case _:
                raise ValueError(f"Unsupported AST format: {self.config.ast_format}")

    def _compress_bytes_constant(self, node):
        """
        Compress a bytes constant node.

        Args:
            node: The AST node to compress

        Returns:
            A JSON representation of the compressed node
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            if self.config.flatten_nodes:
                return {
                    "node_type": "Constant",
                    "value": str(node.value),
                    "kind": "bytes",
                }
            return {
                "node_type": "Constant",
                "fields": {
                    "value": str(node.value),
                    "kind": "bytes",
                }
            }
        return None

    def _compress_module_node(self, node, parent=None):
        """
        Remove a top-level module node (Strategy 5).

        Args:
            node: The AST node to compress
            parent: The parent node

        Returns:
            A JSON representation of the compressed node, or None if not applicable
        """
        if self.config.remove_module_node and isinstance(node, ast.Module) and parent is None:
            return [self._compress_ast(node.body[i], node) for i in range(len(node.body))]
        return None

    def _compress_docstrings(self, node, name, value, fields):
        """
        Compress docstrings (Strategy 1).

        Args:
            node: The AST node
            name: The field name
            value: The field value
            fields: The fields dictionary to update

        Returns:
            The updated value after docstring removal, or the original value if no docstring
        """
        if self.config.compress_docstrings and name == 'body' and isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            docstring = self._extract_docstring(value)
            if docstring:
                fields['docstring'] = docstring
                # Remove the docstring from the body
                return [item for item in value if not (
                        isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and item is value[0])]
        return value

    def _compress_function_args_field(self, node, name, value, fields):
        """
        Compress function arguments (Strategy 3).

        Args:
            node: The AST node
            name: The field name
            value: The field value
            fields: The fields dictionary to update

        Returns:
            True if compression was applied, False otherwise
        """
        if self.config.compress_function_args and name == 'args' and isinstance(node, ast.FunctionDef):
            fields['arguments'] = self._compress_function_args(value)
            return True
        return False

    def _should_remove_ctx_field(self, name):
        """
        Check if a ctx field should be removed (Strategy 4).

        Args:
            name: The field name

        Returns:
            True if the field should be removed, False otherwise
        """
        return self.config.remove_ctx_fields and name == 'ctx'

    def _separate_method_bodies_field(self, node, name, value, fields):
        """
        Separate method bodies (Strategy 6).

        Args:
            node: The AST node
            name: The field name
            value: The field value
            fields: The fields dictionary to update

        Returns:
            True if separation was applied, False otherwise
        """
        if self.config.separate_method_bodies and name == 'body' and isinstance(node, ast.ClassDef):
            method_declarations, method_bodies = self._separate_method_bodies(value)
            fields['method_declarations'] = method_declarations
            fields['method_bodies'] = method_bodies
            # Keep non-method items in the body
            fields[name] = [self._compress_ast(item, node) for item in value if
                            not isinstance(item, ast.FunctionDef)]
            return True
        return False

    def _handle_self_method_call(self, node):
        """
        Handle method calls on self-attributes (part of Strategy 2).

        Args:
            node: The AST node

        Returns:
            A JSON representation of the compressed node, or None if not applicable
        """
        if self.config.compress_special_nodes and isinstance(node, ast.Call) and isinstance(node.func,
                                                                                            ast.Attribute) and isinstance(
                node.func.value, ast.Name) and node.func.value.id == 'self':
            # Create a SelfAttribute node for the method call
            if not self.config.remove_ctx_fields:
                self_attr = {
                    "node_type": "SelfAttribute",
                    "attr": node.func.attr,
                    "ctx": (self._compress_ast(node.func.ctx) if hasattr(node.func, 'ctx') else None),
                }
            else:
                self_attr = {
                    "node_type": "SelfAttribute",
                    "attr": node.func.attr,
                }
            # Create a Call node with the SelfAttribute as the func
            return {
                "node_type": "Call",
                "func": self_attr,
                "args": [self._compress_ast(arg, node) for arg in node.args],
                "keywords": [{
                    "arg": kw.arg,
                    "value": self._compress_ast(kw.value, node)
                } for kw in node.keywords],
            }
        return None

    def _compress_ast(self, node, parent=None):
        """
        Convert an AST node to a JSON representation.

        This method applies various compression strategies based on the configuration:
        1. Compress docstrings - Make docstrings a field in ClassDef or FunctionDef node
        2. Compress special nodes - Make new types of nodes to reduce AST complexity
        3. Compress function args - Make arguments a dictionary field in FunctionDef
        4. Remove ctx fields - Remove redundant context fields (Load/Store)
        5. Remove a module node - Make ClassDef the top-level node
        6. Separate method bodies - Move method definitions into separate fields

        Args:
            node: The AST node to convert
            parent: The parent node (used for context-aware compression)

        Returns:
            A JSON representation of the AST node
        """
        if isinstance(node, ast.AST):
            bytes_constant = self._compress_bytes_constant(node)
            if bytes_constant:
                return bytes_constant

            module_node = self._compress_module_node(node, parent)
            if module_node:
                return module_node

            self_method_call = self._handle_self_method_call(node)
            if self_method_call:
                return self_method_call

            fields = {}

            for name, value in ast.iter_fields(node):
                value = self._compress_docstrings(node, name, value, fields)

                if self._compress_function_args_field(node, name, value, fields):
                    continue

                if self._should_remove_ctx_field(name):
                    continue

                if self._separate_method_bodies_field(node, name, value, fields):
                    continue

                if self.config.compress_special_nodes:
                    compressed = self._compress_special_nodes(node)
                    if compressed is not None:
                        if "node_type" in compressed:
                            return compressed
                        fields.update(compressed)
                        continue

                fields[name] = self._compress_ast(value, node)

            if self.config.flatten_nodes:
                return {"node_type": node.__class__.__name__, **fields}
            return {"node_type": node.__class__.__name__, "fields": fields}
        elif isinstance(node, list):
            return [self._compress_ast(item, parent) for item in node]
        else:
            if isinstance(node, (int, float, str, bool, bytes, type(None))):
                return node
            elif node == Ellipsis:
                return "..."
            else:
                return str(node)

    def _ast_to_markdown(self, node, level=0):
        if isinstance(node, dict) and "node_type" in node:
            md = f"{'#' * (level + 1)} {node['node_type']}\n\n"
            fields = node.get("fields")
            items = fields.items() if isinstance(fields, dict) else (
                (k, v) for k, v in node.items() if k != "node_type"
            )
            for name, value in items:
                if isinstance(value, dict) and "node_type" in value:
                    md += f"**{name}**:\n\n{self._ast_to_markdown(value, level + 1)}\n"
                elif isinstance(value, list) and value and isinstance(value[0], dict) and "node_type" in value[0]:
                    md += f"**{name}**:\n\n"
                    for item in value:
                        md += f"{self._ast_to_markdown(item, level + 1)}\n"
                else:
                    md += f"**{name}**: `{value}`\n\n"
            return md
        else:
            return f"`{node}`\n\n"

    @staticmethod
    def _calculate_ast_statistics(root_dict):
        from collections import Counter

        stats = {
            'total_nodes': 0,
            'max_depth': 0,
            'node_types': Counter(),
            'leaf_nodes': 0,
            'branch_nodes': 0,
            'avg_children': 0.0
        }

        total_children = 0
        nodes_with_children = 0

        def traverse(node, depth=0):
            nonlocal total_children, nodes_with_children

            if not isinstance(node, dict) or "node_type" not in node:
                return

            stats['total_nodes'] += 1
            stats['node_types'][node["node_type"]] += 1
            stats['max_depth'] = max(stats['max_depth'], depth)

            children = []
            fields = node.get("fields")
            items = fields.items() if isinstance(fields, dict) else (
                (k, v) for k, v in node.items() if k != "node_type"
            )
            for _, value in items:
                if isinstance(value, dict) and "node_type" in value:
                    children.append(value)
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict) and "node_type" in item:
                            children.append(item)

            if children:
                stats['branch_nodes'] += 1
                total_children += len(children)
                nodes_with_children += 1
            else:
                stats['leaf_nodes'] += 1

            for child in children:
                traverse(child, depth + 1)

        if isinstance(root_dict, list):
            for item in root_dict:
                traverse(item)
        else:
            traverse(root_dict)

        if nodes_with_children > 0:
            stats['avg_children'] = total_children / nodes_with_children

        return stats

    @staticmethod
    def _extract_docstring(body):
        """
        Extract docstring from the body of a class or function.

        Args:
            body: List of AST nodes representing the body of a class or function

        Returns:
            The docstring if found, otherwise None
        """
        if not body or not isinstance(body, list):
            return None

        first_node = body[0]
        if isinstance(first_node, ast.Expr) and isinstance(first_node.value, ast.Constant) and first_node.value.value != Ellipsis:
            return first_node.value.value

        return None

    @staticmethod
    def _parse_slice(base_type, slice_node):
        """
        Parse slice

        Args:
            base_type: The base type (e.g., List, Dict)
            slice_node: The slice node to parse

        Returns:
            A string representation of the type
        """
        match slice_node:
            case _ if isinstance(slice_node, ast.Name):
                return f"{base_type}[{slice_node.id}]"

            case _ if isinstance(slice_node, ast.Tuple):
                params = []
                for elt in slice_node.elts:
                    if isinstance(elt, ast.Name):
                        params.append(elt.id)
                    else:
                        params.append("Any")
                return f"{base_type}[{', '.join(params)}]"

            case _:
                return f"{base_type}[Any]"

    @staticmethod
    def _handle_attribute_type(annotation):
        """
        Handle attribute type (e.g., module.Type).

        Args:
            annotation: The annotation to parse

        Returns:
            A string representation of the type
        """
        parts = []
        node = annotation
        while isinstance(node, ast.Attribute):
            parts.insert(0, node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.insert(0, node.id)
        return ".".join(parts)

    def _extract_type(self, annotation):
        """
        Extract type as string from an annotation.

        Args:
            annotation: The annotation to extract type from

        Returns:
            A string representation of the type or None
        """
        if annotation is None:
            return None

        match annotation:
            case _ if isinstance(annotation, ast.Name):
                return annotation.id
            case _ if isinstance(annotation, ast.Subscript):
                if not isinstance(annotation.value, ast.Name):
                    return "Any"

                base_type = annotation.value.id

                if not hasattr(annotation, 'slice'):
                    return "Any"

                return self._parse_slice(base_type, annotation.slice)
            case _ if isinstance(annotation, ast.Attribute):
                return self._handle_attribute_type(annotation)
            case _:
                return None

    def _extract_default_value(self, default):
        """
        Extract default value from an AST node.

        Args:
            default: The default value node

        Returns:
            The extracted default value
        """
        # Return None first
        if default is None:
            return None

        # Use match-case for different default value types
        match default:
            case _ if isinstance(default, ast.Constant):
                if isinstance(default.value, bytes):
                    return str(default.value)
                elif default.value == Ellipsis:
                    return "..."
                return default.value
            case _:
                # For complex default values, return the AST node
                return self._compress_ast(default)

    def _positional_and_keyword_arg_parser(self, args, defaults_offset):
        """
        Process positional and keyword-only arguments.

        Args:
            args: The arguments object
            defaults_offset: Offset for default values

        Returns:
            List of processed arguments
        """
        result = []

        for i, arg in enumerate(args.args):
            arg_info = {
                "name": arg.arg,
                "type": self._extract_type(arg.annotation),
                "default_value": None,
                "is_vararg": False,
                "is_kwarg": False
            }

            if i >= defaults_offset:
                default = args.defaults[i - defaults_offset]
                arg_info["default_value"] = self._extract_default_value(default)

            result.append(arg_info)
        for i, kwarg in enumerate(args.kwonlyargs):
            arg_info = {
                "name": kwarg.arg,
                "type": self._extract_type(kwarg.annotation),
                "default_value": None,
                "is_vararg": False,
                "is_kwarg": False
            }

            if i < len(args.kw_defaults) and args.kw_defaults[i]:
                arg_info["default_value"] = self._extract_default_value(args.kw_defaults[i])

            result.append(arg_info)

        return result

    def _args_kwargs_parser(self, args):
        """
        Process *args and **kwargs.

        Args:
            args: The arguments object

        Returns:
            List of processed arguments
        """
        result = []

        if args.vararg:
            arg_info = {
                "name": args.vararg.arg,
                "type": self._extract_type(args.vararg.annotation),
                "default_value": None,
                "is_vararg": True,
                "is_kwarg": False
            }
            result.append(arg_info)
        if args.kwarg:
            arg_info = {
                "name": args.kwarg.arg,
                "type": self._extract_type(args.kwarg.annotation),
                "default_value": None,
                "is_vararg": False,
                "is_kwarg": True
            }
            result.append(arg_info)

        return result

    def _compress_function_args(self, args):
        """
        Compress function arguments into a dictionary.

        Args:
            args: The arguments object of a function definition

        Returns:
            A list of argument objects with name, type, default_value, is_vararg, and is_kwarg fields
        """
        defaults_offset = len(args.args) - len(args.defaults)

        result = self._positional_and_keyword_arg_parser(args, defaults_offset)

        result.extend(self._args_kwargs_parser(args))

        return result

    def _separate_method_bodies(self, body):
        """
        Separate method declarations from their bodies in a class definition.

        Args:
            body: List of AST nodes representing the body of a class

        Returns:
            A tuple of (method_declarations, method_bodies)
        """
        method_declarations = []
        method_bodies = []

        for node in body:
            if isinstance(node, ast.FunctionDef):
                method_decl = {
                    "node_type": "FunctionDef",
                    "name": node.name,
                    "arguments": self._compress_function_args(
                        node.args) if self.config.compress_function_args else self._compress_ast(node.args),
                    "returns": self._compress_ast(node.returns) if node.returns else None,
                    "decorator_list": self._compress_ast(node.decorator_list),
                }

                if self.config.compress_docstrings:
                    docstring = self._extract_docstring(node.body)
                    if docstring:
                        method_decl["docstring"] = docstring

                method_declarations.append(method_decl)

                method_body = self._compress_ast(node)
                method_bodies.append(method_body)

        return method_declarations, method_bodies

    def _compress_self_attribute_node(self, node):
        """
        Compress self-attribute access (e.g., self.name, self.age).

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self':
            if not self.config.remove_ctx_fields:
                return {
                    "node_type": "SelfAttribute",
                    "attr": node.attr,
                    "ctx": (self._compress_ast(node.ctx) if hasattr(node, 'ctx') else None),
                }
            else:
                return {
                    "node_type": "SelfAttribute",
                    "attr": node.attr,
                }
        return None

    def _compress_super_call_node(self, node):
        """
        Compress super calls.

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value,
                                                                                              ast.Call) and isinstance(
            node.func.value.func, ast.Name) and node.func.value.func.id == 'super':
            return {
                "super_call": {
                    "method": node.func.attr,
                    "args": [self._compress_ast(arg) for arg in node.args],
                    "keywords": [{
                        "arg": kw.arg,
                        "value": self._compress_ast(kw.value)
                    } for kw in node.keywords]
                }
            }
        return None

    def _compress_try_except_node(self, node):
        """
        Compress try/except blocks.

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        if isinstance(node, ast.Try):
            result = {
                "node_type": "Try",
                "try_body": self._compress_ast(node.body),
                "except_handlers": []
            }

            for handler in node.handlers:
                except_handler = {
                    "type": self._compress_ast(handler.type) if handler.type else None,
                    "name": handler.name,
                    "body": self._compress_ast(handler.body)
                }
                result["except_handlers"].append(except_handler)

            if node.orelse:
                result["else_body"] = self._compress_ast(node.orelse)

            if node.finalbody:
                result["finally_body"] = self._compress_ast(node.finalbody)

            return result
        return None

    def _compress_if_else_node(self, node):
        """
        Compress if/else statements.

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        if isinstance(node, ast.If):
            branches = []
            current_node = node
            final_else = None

            while isinstance(current_node, ast.If):
                branches.append({
                    "test": self._compress_ast(current_node.test),
                    "body": self._compress_ast(current_node.body)
                })
                if len(current_node.orelse) == 1 and isinstance(current_node.orelse[0], ast.If):
                    current_node = current_node.orelse[0]
                else:
                    if current_node.orelse:
                        final_else = self._compress_ast(current_node.orelse)
                    break

            return {
                "node_type": "If",
                "branches": branches,
                "else_body": final_else
            }
        return None

    def _compress_for_loop_node(self, node):
        """
        Compress for loops.

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        if isinstance(node, ast.For):
            result = {
                "node_type": "For",
                "for_target": self._compress_ast(node.target),
                "for_iter": self._compress_ast(node.iter),
                "for_body": self._compress_ast(node.body)
            }

            if node.orelse:
                result["for_else"] = self._compress_ast(node.orelse)

            return result
        return None

    def _compress_while_loop_node(self, node):
        """
        Compress while loops.

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        if isinstance(node, ast.While):
            result = {
                "node_type": "While",
                "while_test": self._compress_ast(node.test),
                "while_body": self._compress_ast(node.body),
            }

            if node.orelse:
                result["while_else"] = self._compress_ast(node.orelse)

            return result
        return None

    def _compress_special_nodes(self, node):
        """
        Compress special node types to reduce AST complexity.

        Args:
            node: The AST node

        Returns:
            A dictionary of compressed fields if applicable, None otherwise
        """
        result = self._compress_self_attribute_node(node)
        if result is not None:
            return result

        if isinstance(node, ast.Return):
            return {"return_value": self._compress_ast(node.value) if node.value else None}

        result = self._compress_super_call_node(node)
        if result is not None:
            return result

        result = self._compress_try_except_node(node)
        if result is not None:
            return result

        result = self._compress_if_else_node(node)
        if result is not None:
            return result

        result = self._compress_for_loop_node(node)
        if result is not None:
            return result

        result = self._compress_while_loop_node(node)
        if result is not None:
            return result
        return None
