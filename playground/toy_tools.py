from langchain.tools import tool

@tool(parse_docstring=True)
def get_sum(a: int, b: int) -> int:
    """Add two numbers together.
    
    Args:
        a (int): The first number.
        b (int): The second number.

    Returns:
        int: The sum of the two numbers."""
    return a + b

@tool(parse_docstring=True)
def get_area(bboxes: list[list[float]]) -> float:
    """Input a series of bounding boxes, such as [x_min, y_min, x_max, y_max], and return the total area. The total area is the sum of the areas of each bounding box, without considering overlapping areas.
    
    Args:
        bboxes (list[list[float]]): A list of bounding boxes, where each bounding box is represented as [x_min, y_min, x_max, y_max].

    Returns:
        float: The total area of the bounding boxes."""
    total_area = 0
    for bbox in bboxes:
        x_min, y_min, x_max, y_max = bbox
        area = (x_max - x_min) * (y_max - y_min)
        total_area += area
    return total_area

