"""Extended Format Support Module

Feature: EXTENDED_FORMATS
Introduced: csv
Lifecycle: ACTIVE

Adds parsing support for:
  - XML (configuration, data, SOAP)
  - YAML/YML (configuration, Kubernetes, Ansible)
  - PowerShell (.ps1, .psm1, .psd1)
  - Shell scripts (.sh, .bash, .zsh)
  - Python (.py)
  - SQL (.sql)
  - Log files (.log)
  - Config files (.ini, .conf, .cfg)
  - reStructuredText (.rst)
  - Code (.js, .ts, .java, .cs, .go, .rb, .php)
"""

import os
import re


def get_extended_extensions():
    """Return list of additionally supported extensions"""
    return [
        # Configuration
        ".xml", ".yaml", ".yml", ".ini", ".conf", ".cfg", ".toml",
        # Scripts
        ".ps1", ".psm1", ".psd1",  # PowerShell
        ".sh", ".bash", ".zsh",    # Shell
        ".py", ".pyw",             # Python
        ".sql",                    # SQL
        # Code
        ".js", ".ts", ".jsx", ".tsx",  # JavaScript/TypeScript
        ".java", ".kt",                 # Java/Kotlin
        ".cs", ".vb",                   # .NET
        ".go",                          # Go
        ".rb",                          # Ruby
        ".php",                         # PHP
        ".c", ".cpp", ".h", ".hpp",     # C/C++
        ".rs",                          # Rust
        # Logs and text
        ".log", ".logs",
        ".rst",                         # reStructuredText
        # Data
        ".ndjson", ".jsonl",           # JSON Lines
    ]


def parse_xml(file_path):
    """Parse XML file to readable text"""
    try:
        import xml.etree.ElementTree as ET
        
        # Try multiple encodings
        content = None
        for enc in ['utf-8', 'utf-16', 'iso-8859-1', 'cp1252']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if not content:
            with open(file_path, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        # Parse XML
        root = ET.fromstring(content)
        
        # Extract text content recursively
        def extract_text(elem, depth=0):
            parts = []
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            
            # Add tag with attributes
            attrs = ' '.join(f'{k}="{v}"' for k, v in elem.attrib.items())
            if attrs:
                parts.append(f"{'  '*depth}{tag} ({attrs}):")
            elif elem.text and elem.text.strip():
                parts.append(f"{'  '*depth}{tag}: {elem.text.strip()}")
            
            # Process children
            for child in elem:
                parts.extend(extract_text(child, depth + 1))
            
            return parts
        
        text_lines = extract_text(root)
        text = '\n'.join(text_lines)
        
        return text, {
            "filename": os.path.basename(file_path),
            "parser": "xml",
            "root_tag": root.tag,
            "element_count": len(list(root.iter())),
        }
    except Exception as e:
        # Fallback: return raw content
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "xml_raw", "error": str(e)}
        except Exception:
            return "", {"error": str(e)}


def parse_yaml(file_path):
    """Parse YAML file to readable text"""
    try:
        import yaml
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Parse YAML
        try:
            data = yaml.safe_load(content)
        except Exception:
            # If parsing fails, return raw content
            return content, {"parser": "yaml_raw"}
        
        # Convert to readable format
        def yaml_to_text(obj, prefix=""):
            parts = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, (dict, list)):
                        parts.append(f"{prefix}{k}:")
                        parts.extend(yaml_to_text(v, prefix + "  "))
                    else:
                        parts.append(f"{prefix}{k}: {v}")
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    if isinstance(item, (dict, list)):
                        parts.append(f"{prefix}- item {i+1}:")
                        parts.extend(yaml_to_text(item, prefix + "  "))
                    else:
                        parts.append(f"{prefix}- {item}")
            else:
                parts.append(f"{prefix}{obj}")
            return parts
        
        text = '\n'.join(yaml_to_text(data))
        
        return text, {
            "filename": os.path.basename(file_path),
            "parser": "yaml",
            "keys": list(data.keys()) if isinstance(data, dict) else [],
        }
    except ImportError:
        # No PyYAML, return raw
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read(), {"parser": "yaml_raw", "note": "PyYAML not installed"}
    except Exception as e:
        return "", {"error": str(e)}


def parse_code(file_path, language=None):
    """Parse code file with syntax-aware formatting"""
    ext = os.path.splitext(file_path)[1].lower()
    
    # Language detection
    lang_map = {
        '.ps1': 'powershell', '.psm1': 'powershell', '.psd1': 'powershell',
        '.sh': 'bash', '.bash': 'bash', '.zsh': 'zsh',
        '.py': 'python', '.pyw': 'python',
        '.sql': 'sql',
        '.js': 'javascript', '.jsx': 'javascript',
        '.ts': 'typescript', '.tsx': 'typescript',
        '.java': 'java', '.kt': 'kotlin',
        '.cs': 'csharp', '.vb': 'vbnet',
        '.go': 'go',
        '.rb': 'ruby',
        '.php': 'php',
        '.c': 'c', '.cpp': 'cpp', '.h': 'c', '.hpp': 'cpp',
        '.rs': 'rust',
    }
    
    lang = language or lang_map.get(ext, 'text')
    
    try:
        # Read with encoding fallback
        content = None
        for enc in ['utf-8', 'utf-16', 'cp1252', 'iso-8859-1']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if not content:
            with open(file_path, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        # Extract documentation and structure
        lines = content.split('\n')
        
        # Count meaningful content
        code_lines = 0
        comment_lines = 0
        blank_lines = 0
        functions = []
        classes = []
        
        # Language-specific patterns
        if lang in ['powershell']:
            func_pattern = r'^\s*function\s+([A-Za-z_][A-Za-z0-9_-]*)'
            comment_chars = '#'
        elif lang in ['python']:
            func_pattern = r'^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)'
            comment_chars = '#'
        elif lang in ['bash', 'zsh']:
            func_pattern = r'^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\)'
            comment_chars = '#'
        elif lang in ['sql']:
            func_pattern = r'(?:CREATE\s+(?:PROCEDURE|FUNCTION)\s+)([A-Za-z_][A-Za-z0-9_]*)'
            comment_chars = '--'
        elif lang in ['javascript', 'typescript']:
            func_pattern = r'(?:function\s+|const\s+|let\s+|var\s+)([A-Za-z_][A-Za-z0-9_]*)\s*(?:=\s*(?:async\s*)?\(|[\(])'
            comment_chars = '//'
        elif lang in ['java', 'csharp', 'kotlin', 'go', 'rust', 'cpp', 'c']:
            func_pattern = r'(?:public|private|protected|static|async|func|fn)?\s*(?:[A-Za-z_<>\[\]]+\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\('
            comment_chars = '//'
        else:
            func_pattern = r'function\s+([A-Za-z_][A-Za-z0-9_]*)'
            comment_chars = '#'
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                blank_lines += 1
            elif stripped.startswith(comment_chars):
                comment_lines += 1
            else:
                code_lines += 1
                
                # Find functions
                match = re.search(func_pattern, line, re.IGNORECASE)
                if match:
                    functions.append(match.group(1))
                
                # Find classes
                class_match = re.search(r'^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)', line)
                if class_match:
                    classes.append(class_match.group(1))
        
        # Build enhanced text with metadata header
        header_parts = [
            f"# File: {os.path.basename(file_path)}",
            f"# Language: {lang}",
            f"# Lines: {len(lines)} (code: {code_lines}, comments: {comment_lines})",
        ]
        
        if functions:
            header_parts.append(f"# Functions: {', '.join(functions[:10])}")
        if classes:
            header_parts.append(f"# Classes: {', '.join(classes[:10])}")
        
        header_parts.append("")
        
        enhanced_content = '\n'.join(header_parts) + content
        
        return enhanced_content, {
            "filename": os.path.basename(file_path),
            "parser": "code",
            "language": lang,
            "lines": len(lines),
            "code_lines": code_lines,
            "comment_lines": comment_lines,
            "functions": functions[:20],
            "classes": classes[:10],
        }
    except Exception as e:
        return "", {"error": str(e)}


def parse_log(file_path):
    """Parse log file with structure detection"""
    try:
        # Read with encoding fallback
        content = None
        for enc in ['utf-8', 'utf-16', 'cp1252', 'iso-8859-1']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if not content:
            with open(file_path, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        lines = content.split('\n')
        
        # Detect log patterns
        error_count = 0
        warn_count = 0
        info_count = 0
        
        error_lines = []
        
        for line in lines:
            line_lower = line.lower()
            if 'error' in line_lower or 'exception' in line_lower or 'fatal' in line_lower:
                error_count += 1
                if len(error_lines) < 10:
                    error_lines.append(line[:200])
            elif 'warn' in line_lower:
                warn_count += 1
            elif 'info' in line_lower:
                info_count += 1
        
        # Add summary header
        header = [
            f"# Log file: {os.path.basename(file_path)}",
            f"# Total lines: {len(lines)}",
            f"# Errors: {error_count}, Warnings: {warn_count}, Info: {info_count}",
        ]
        
        if error_lines:
            header.append("# Sample errors:")
            for err in error_lines[:5]:
                header.append(f"#   {err[:100]}")
        
        header.append("")
        
        enhanced_content = '\n'.join(header) + content
        
        return enhanced_content, {
            "filename": os.path.basename(file_path),
            "parser": "log",
            "lines": len(lines),
            "errors": error_count,
            "warnings": warn_count,
            "sample_errors": error_lines[:5],
        }
    except Exception as e:
        return "", {"error": str(e)}


def parse_ini(file_path):
    """Parse INI/conf file to readable text"""
    try:
        import configparser
        
        config = configparser.ConfigParser()
        config.read(file_path, encoding='utf-8')
        
        parts = [f"# Configuration file: {os.path.basename(file_path)}", ""]
        
        for section in config.sections():
            parts.append(f"[{section}]")
            for key, value in config.items(section):
                parts.append(f"  {key} = {value}")
            parts.append("")
        
        return '\n'.join(parts), {
            "filename": os.path.basename(file_path),
            "parser": "ini",
            "sections": config.sections(),
        }
    except Exception as e:
        # Fallback: read raw
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "ini_raw", "error": str(e)}
        except Exception:
            return "", {"error": str(e)}


def parse_extended_format(file_path):
    """Main entry point for extended format parsing
    
    Returns:
        tuple: (text, metadata) or None if not an extended format
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    # XML
    if ext == '.xml':
        return parse_xml(file_path)
    
    # YAML
    if ext in ['.yaml', '.yml']:
        return parse_yaml(file_path)
    
    # Code files
    code_exts = [
        '.ps1', '.psm1', '.psd1',
        '.sh', '.bash', '.zsh',
        '.py', '.pyw',
        '.sql',
        '.js', '.ts', '.jsx', '.tsx',
        '.java', '.kt',
        '.cs', '.vb',
        '.go', '.rb', '.php',
        '.c', '.cpp', '.h', '.hpp',
        '.rs',
    ]
    if ext in code_exts:
        return parse_code(file_path)
    
    # Log files
    if ext in ['.log', '.logs']:
        return parse_log(file_path)
    
    # Config files
    if ext in ['.ini', '.conf', '.cfg']:
        return parse_ini(file_path)
    
    # TOML (treat as YAML-like)
    if ext == '.toml':
        try:
            import tomllib
            with open(file_path, 'rb') as f:
                data = tomllib.load(f)
            # Convert to readable text
            import json
            text = json.dumps(data, indent=2)
            return text, {"parser": "toml", "filename": os.path.basename(file_path)}
        except Exception:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "toml_raw"}
    
    # JSON Lines / NDJSON
    if ext in ['.ndjson', '.jsonl']:
        try:
            import json
            lines = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        lines.append(json.dumps(obj, indent=2))
            return '\n---\n'.join(lines), {"parser": "jsonl", "records": len(lines)}
        except Exception as e:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "jsonl_raw", "error": str(e)}
    
    # RST (reStructuredText)
    if ext == '.rst':
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read(), {"parser": "rst", "filename": os.path.basename(file_path)}
    
    # Not an extended format
    return None


# Test
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        result = parse_extended_format(sys.argv[1])
        if result:
            text, meta = result
            print(f"Parser: {meta.get('parser')}")
            print(f"Text length: {len(text)}")
            print("---")
            print(text[:500])
        else:
            print("Not an extended format")
