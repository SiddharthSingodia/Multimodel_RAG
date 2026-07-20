from langchain_core.tools import tool

@tool
def calculate_financial_delta(current_year_value: float, previous_year_value: float) -> str:
    """Calculate the absolute delta and percentage change between two financial values. Useful for computing year-over-year growth."""
    delta = current_year_value - previous_year_value
    if previous_year_value != 0:
        pct_change = (delta / previous_year_value) * 100
        return f"Delta: {delta:.2f}, Percentage Change: {pct_change:.2f}%"
    return f"Delta: {delta:.2f}, Percentage Change: N/A (previous year is 0)"
