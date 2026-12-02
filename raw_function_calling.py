from dotenv import load_dotenv
from langsmith import traceable
import ollama


load_dotenv()

MODEL = "qwen3:4b"

orders = [
    {
        "amount": 1299.99,
        "product_name": "PS5",
        "delivery_time": "50mins",
        "status": "on the way",
    },
    {
        "amount": 500,
        "product_name": "Laptop",
        "delivery_time": "1hr",
        "status": "deilvered",
    },
    {
        "amount": 200,
        "product_name": "iphone",
        "delivery_time": "1hr 30mins",
        "status": "deilvered",
    },
]


def convert_to_minutes(delivery_time: str) -> float:
    delivery_time = delivery_time.lower().replace(" ", "")

    if "hr" in delivery_time:
        return float(delivery_time.replace("hrs", "").replace("hr", "")) * 60

    elif "min" in delivery_time:
        return float(delivery_time.replace("mins", "").replace("min", ""))

    else:
        raise ValueError("Invalid delivery time format")


@traceable(run_type="tool")
def get_order_details(product_name: str) -> dict:
    """
    Get compelete order based on product_name
    argument:
       product_name: "Used to get the product data from orders"
    returns:
       Get the product order and Returns a dict
    """
    for order in orders:
        if order["product_name"] == product_name:
            print(f"got order details {order['product_name']}")
            return order


@traceable(run_type="tool")
def is_refund_eligible(order_data: dict) -> bool:
    """
     This tool check whether is user is eligible for refund based on the deilvery time and status
     argument:
         order_data: this contain the complete order data of a product with  deilvery_time , status and other info
    returns:
       This return a boolean user is eligible for refund or not
    """

    delivery_time = convert_to_minutes(order_data["delivery_time"])
    deilvery_status = order_data["status"]

    if delivery_time > 30 and deilvery_status == "on the way":
        print(
            f"eligible for refund since the estimate deilvery time is {order_data['delivery_time']} which is more than 30mins"
        )
        return True
    else:
        print(
            f"not eligible for refund since the estimate deilvery time is {order_data['delivery_time']} which is less than 30mins and status is {order_data['status']}"
        )
        return False


@traceable(run_type="tool")
def get_refund(order_data: dict, is_refund_eligible: bool) -> str:
    """
     This tool provides the refund acmount for the eligible order
     argument:
         order_data: this contain the complete order data of a product with  deilvery_time , status and other info
         is_refund_eligible: this order is eligible for refund or not
    return :
        this returns refund amount
    """
    print(
        f"This order {'is eligible for refund' if is_refund_eligible else 'not eligible for refund'}"
    )

    if is_refund_eligible:
        return f"The refund amount is {order_data['amount']}"
    else:
        return f"The refund amount is {order_data['amount']}, since not eligible for refund"


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": "Get compelete order based on product_name",
            "parameters": {
                "type": "object",
                "properties": {"product_name": {"type": "string"}},
                "required": ["product_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "is_refund_eligible",
            "description": "This tool check whether is user is eligible for refund based on the deilvery time and status",
            "parameters": {
                "type": "object",
                "required": ["order_data"],
                "properties": {
                    "order_data": {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "integer"},
                            "product_name": {"type": "string"},
                            "delivery_time": {"type": "string"},
                            "status": {"type": "string"},
                        },
                        "required": [
                            "amount",
                            "product_name",
                            "delivery_time",
                            "status",
                        ],
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_refund",
            "description": "Get the refund amount based on refund eligibility",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_data": {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "integer"},
                            "product_name": {"type": "string"},
                            "delivery_time": {"type": "string"},
                            "status": {"type": "string"},
                        },
                        "required": [
                            "amount",
                            "product_name",
                            "delivery_time",
                            "status",
                        ],
                    },
                    "is_refund_eligible": {
                        "type": "boolean",
                        "description": "Eligibility result returned by the is_refund_eligible tool",
                    },
                },
                "required": ["order_data", "is_refund_eligible"],
            },
        },
    },
]

@traceable(name="Ollama Chat", run_type="llm")
def get_ollama_chat(messages):
    return ollama.chat(model=MODEL, tools=tools, messages=messages)


@traceable(name="Agent looping")
def run_agent(query: str) -> str:

    tool_by_name = {
        "get_order_details": get_order_details,
        "is_refund_eligible": is_refund_eligible,
        "get_refund": get_refund,
    }

    messages = [
        {
            "role": "system",
            "content": """
                 I am a shopping help assistance, based on my query get the order details and check whether i am eligible for refund or not if eligible refund the amount 
                 IMPORTANT STEPS DON'T IGNORE:
                 1. Get the order details based on product_name , call get_order_details tool first and get the complete order of that product 
                 2. Check if the product is eligible for refund or not , based on delivery_time and status use is_refund_eligible tool to get the result don't calculate manually call this tool only after get_order_details 
                 3. Get the refund amount , once u got the order details and is refund is eligible or not, use get_refund to get refund
           """,
        },
        {"role": "user", "content": query},
    ]

    for i in range(1, 10, 1):
        response = get_ollama_chat(messages=messages)
        ai_response = response.message

        if not ai_response.tool_calls:
            print(ai_response)
            return ai_response.content

        execute_tool_call = ai_response.tool_calls[0]

        tool_call_name = execute_tool_call.function.name
        tool_call_agrument = execute_tool_call.function.arguments

        selected_tool_call = tool_by_name.get(tool_call_name)
        execute_selected_tool_call = selected_tool_call(**tool_call_agrument)
        messages.append(ai_response)

        messages.append(
            {
                "role": "tool",
                "content": str(execute_selected_tool_call),
                "tool_name": tool_call_name,
            }
        )


def main() -> str:
    result = run_agent(
        "I have ordered Laptop, can u check when i will get my order deilvered , i have waiting for more than 30mins also check whether i am eligible for refund"
    )
    print(result)


if __name__ == "__main__":
    main()
