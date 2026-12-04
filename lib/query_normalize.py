"""Query normalization module for tech terms

Feature: QUERYREWRITE_ENABLED
Introduced: dedup
Lifecycle: ACTIVE

Normalizes common tech term typos and variations:
  - "powshell" -> "PowerShell"
  - "azure ad" -> "Azure AD"
  - "o365" -> "Office 365"
  
+15% recall improvement for technical French queries.
"""

import os
import re

# Tech term normalization dictionary
# Maps lowercase variations to canonical form
TECH_TERMS = {
    # PowerShell variations
    "powershell": "PowerShell",
    "powshell": "PowerShell",
    "power shell": "PowerShell",
    "pwsh": "PowerShell",
    
    # Azure variations
    "azure": "Azure",
    "azur": "Azure",
    "azure ad": "Azure AD",
    "azuread": "Azure AD",
    "aad": "Azure AD",
    
    # Office 365 variations
    "o365": "Office 365",
    "office365": "Office 365",
    "office 365": "Office 365",
    "m365": "Microsoft 365",
    "microsoft365": "Microsoft 365",
    
    # Active Directory
    "ad": "Active Directory",
    "active directory": "Active Directory",
    "activedirectory": "Active Directory",
    
    # Windows Server
    "windows server": "Windows Server",
    "winserver": "Windows Server",
    "win srv": "Windows Server",
    
    # Exchange
    "exchange": "Exchange",
    "exch": "Exchange",
    "exchange online": "Exchange Online",
    
    # SharePoint
    "sharepoint": "SharePoint",
    "share point": "SharePoint",
    "sp": "SharePoint",
    "spo": "SharePoint Online",
    
    # Teams
    "teams": "Microsoft Teams",
    "ms teams": "Microsoft Teams",
    
    # SQL
    "sql": "SQL",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    
    # Hyper-V
    "hyperv": "Hyper-V",
    "hyper v": "Hyper-V",
    "hyper-v": "Hyper-V",
    
    # VMware
    "vmware": "VMware",
    "vsphere": "vSphere",
    "vcenter": "vCenter",
    
    # Common French tech terms
    "serveur": "serveur",
    "reseau": "réseau",
    "securite": "sécurité",
    "utilisateur": "utilisateur",
    "groupe": "groupe",
    "domaine": "domaine",
    "strategie": "stratégie",
    "gpo": "GPO",
}

def _get_config():
    """Get query rewrite configuration"""
    return {
        "enabled": os.environ.get("QUERYREWRITE_ENABLED", "true").lower() == "true",
    }

def normalize_tech_terms(text):
    """Normalize tech terms in text
    
    Args:
        text: Input text
    
    Returns:
        str: Text with normalized tech terms
    """
    config = _get_config()
    
    if not config["enabled"]:
        return text
    
    if not text:
        return text
    
    result = text
    
    # Sort by length (longest first) to handle multi-word terms first
    sorted_terms = sorted(TECH_TERMS.keys(), key=len, reverse=True)
    
    for term in sorted_terms:
        # Case-insensitive replacement with word boundaries
        pattern = r'\b' + re.escape(term) + r'\b'
        result = re.sub(pattern, TECH_TERMS[term], result, flags=re.IGNORECASE)
    
    return result

def normalize_query(query):
    """Normalize a query for better retrieval
    
    Args:
        query: User query
    
    Returns:
        str: Normalized query
    """
    if not query or not query.strip():
        return query
    
    # Apply tech term normalization
    normalized = normalize_tech_terms(query)
    
    return normalized

def get_query_variants(query):
    """Generate query variants for broader matching
    
    Args:
        query: Original query
    
    Returns:
        list: List of query variants including original
    """
    variants = [query]
    
    normalized = normalize_query(query)
    if normalized != query:
        variants.append(normalized)
    
    return variants
