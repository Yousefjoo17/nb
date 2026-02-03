import json
import re
from typing import Optional, Dict, Any, Tuple


def extract_graph_data(response_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Extract graph data and remaining text from an AI response.
    
    Args:
        response_text: The full response text from the AI
        
    Returns:
        Tuple of (graph_data, remaining_text) where:
        - graph_data: Parsed JSON data for Chart.js if found, None otherwise
        - remaining_text: Text content without the graph data, or original text if no graph found
    """
    if not response_text:
        return None, response_text
    
    # Look for <graph> tags in the response
    graph_pattern = r'<graph>\s*(.*?)\s*</graph>'
    graph_match = re.search(graph_pattern, response_text, re.DOTALL)
    
    if not graph_match:
        return None, response_text
    
    try:
        # Extract the JSON content between the tags
        json_content = graph_match.group(1).strip()
        
        # Parse the JSON data
        graph_data = json.loads(json_content)
        
        # Remove the graph tags and content from the text
        remaining_text = re.sub(graph_pattern, '', response_text, flags=re.DOTALL).strip()
        
        return graph_data, remaining_text
        
    except json.JSONDecodeError as e:
        # If JSON parsing fails, return the original text and log the error
        print(f"Failed to parse graph JSON: {e}")
        return None, response_text
    except Exception as e:
        # Handle any other errors
        print(f"Error extracting graph data: {e}")
        return None, response_text


def validate_chartjs_data(graph_data: Dict[str, Any]) -> bool:
    """
    Validate that the extracted data is compatible with Chart.js.
    
    Args:
        graph_data: The parsed graph data dictionary
        
    Returns:
        True if the data is valid Chart.js format, False otherwise
    """
    try:
        # Check required top-level keys
        if 'type' not in graph_data or 'data' not in graph_data:
            return False
        
        # Check data structure
        data = graph_data['data']
        if 'labels' not in data or 'datasets' not in data:
            return False
        
        # Check datasets structure
        datasets = data['datasets']
        if not isinstance(datasets, list) or len(datasets) == 0:
            return False
        
        # Check first dataset has required fields
        first_dataset = datasets[0]
        if 'data' not in first_dataset:
            return False
        
        # Check that labels and data arrays have matching lengths
        labels = data['labels']
        for dataset in datasets:
            if len(dataset['data']) != len(labels):
                return False
        
        return True
        
    except Exception:
        return False


def format_graph_response(graph_data: Dict[str, Any], text_before: str = "", text_after: str = "") -> str:
    """
    Format a complete response with graph data and surrounding text.
    
    Args:
        graph_data: The Chart.js compatible data
        text_before: Text to include before the graph
        text_after: Text to include after the graph
        
    Returns:
        Formatted response string with <graph> tags
    """
    response_parts = []
    
    if text_before:
        response_parts.append(text_before.strip())
    
    # Add the graph data
    graph_json = json.dumps(graph_data, indent=2)
    response_parts.append(f"<graph>\n{graph_json}\n</graph>")
    
    if text_after:
        response_parts.append(text_after.strip())
    
    return "\n\n".join(response_parts)


# Example usage and testing
if __name__ == "__main__":
    # Test the parser with a sample response
    sample_response = """Here's the analysis of your quarterly sales data:

<graph>
{
  "type": "bar",
  "data": {
    "labels": ["Q1", "Q2", "Q3", "Q4"],
    "datasets": [{
      "label": "Sales",
      "data": [65, 59, 80, 81],
      "backgroundColor": "rgba(54, 162, 235, 0.2)",
      "borderColor": "rgba(54, 162, 235, 1)",
      "borderWidth": 1
    }]
  },
  "options": {
    "responsive": true,
    "plugins": {
      "title": {
        "display": true,
        "text": "Quarterly Sales Performance"
      }
    }
  }
}
</graph>

This shows a clear upward trend in Q4 sales."""
    
    graph_data, remaining_text = extract_graph_data(sample_response)
    
    if graph_data:
        print("Graph data extracted successfully!")
        print(f"Chart type: {graph_data['type']}")
        print(f"Labels: {graph_data['data']['labels']}")
        print(f"Data: {graph_data['data']['datasets'][0]['data']}")
        print(f"Remaining text: {remaining_text}")
        
        # Validate the data
        if validate_chartjs_data(graph_data):
            print("✅ Data is valid Chart.js format")
        else:
            print("❌ Data is not valid Chart.js format")
    else:
        print("No graph data found in response")

