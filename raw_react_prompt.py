import inspect
import re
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
        "status": "delivered",
    },
    {
        "amount": 200,
        "product_name": "iphone",
        "delivery_time": "1hr 30mins",
        "status": "delivered",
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

tool_by_name = {
    "get_order_details": get_order_details,
    "is_refund_eligible": is_refund_eligible,
    "get_refund": get_refund,
}


def get_tool_description(tool_dict: dict):
    description = []
    for tool_name, tool_function in tool_dict.items():
        # remove the traceable
        original_function = getattr(tool_function, "__wrapper__", tool_function)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(tool_function) or ""
        description.append(f"{tool_name}{signature} -- {docstring}")
    return "/n".join(description)


tool_descriptions = get_tool_description(tool_by_name)
tool_names = ", ".join(tool_by_name.keys())

react_prompt = f"""
STRICT RULES — you must follow these exactly:
                  I am a shopping help assistance, based on my query get the order details and check whether i am eligible for refund or not if eligible refund the amount 
                 IMPORTANT STEPS DON'T IGNORE:
                 1. Get the order details based on product_name , call get_order_details tool first and get the complete order of that product 
                 2. Check if the product is eligible for refund or not , based on delivery_time and status use is_refund_eligible tool to get the result don't calculate manually call this tool only after get_order_details 
                 3. Get the refund amount , once u got the order details and is refund is eligible or not, use get_refund to get refund

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""


@traceable(name="Ollama Chat", run_type="llm")
def get_ollama_chat(messages, options):
    return ollama.chat(model=MODEL, messages=messages, options=options)


@traceable(name="Agent looping")
def run_agent(question: str) -> str:

    prompt = react_prompt.format(question=question)
    scratchpad = ""

    for i in range(1, 10, 1):
        full_prompt = prompt + scratchpad
        response = get_ollama_chat(
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObbservation"], "temperature": 0},
        )
        output = response.message.content

        print(f"  [Parsing] Looking for Final Answer in LLM output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"  [Parsed] Final Answer: {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer

        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break
 

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

       # Split comma-separated args; strip key= prefix if LLM outputs key=value format
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"  [Tool Executing] {tool_name}({args})...")
        if tool_name not in tools:
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            observation = str(tools[tool_name](*args))


        print(f"  [Tool Result] {observation}")

        # CHANGE 7: History is one growing string re-sent every iteration (replaces messages.append).
        scratchpad += f"{output}\nObservation: {observation}\nThought:"


    print("ERROR: Max iterations reached without a final answer")
    return None


def main() -> str:
    result = run_agent(
        "I have ordered PS5, can u check when i will get my order delivered , i have waiting for more than 60mins also check whether i am eligible for refund"
    )
    print(result)


if __name__ == "__main__":
    main()
