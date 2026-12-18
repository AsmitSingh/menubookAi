# menubookAi
An AI-powered restaurant order management system built with Python and LangGraph. Implements stateful order processing, menu and inventory validation, customer interaction for partial availability, and automated cooking and serving workflows with conditional routing and retry handling. 
## Features

- **Order Extraction:** Identifies food items and quantities from customer messages.
- **Menu Validation:** Checks requested dishes and their availability.
- **Inventory Management:** Handles fully available, partially available, and unavailable orders.
- **Customer Interaction:** Allows customers to accept partial orders or place a new order.
- **Cooking Workflow:** Simulates food preparation with success/failure handling.
- **Serving Workflow:** Manages serving operations and retry attempts.
- **Conditional Routing:** Uses LangGraph to control transitions between workflow stages.
- **Retry Mechanism:** Handles cooking and serving failures with retry limits.
- **LLM Integration:** Includes a separate Groq-powered implementation for structured order extraction.

## Tech Stack

- **Language:** Python
- **Workflow Orchestration:** LangGraph
- **LLM Framework:** LangChain
- **LLM Provider:** Groq
- **Data Validation:** Pydantic
- **Environment Management:** python-dotenv

## Project Structure

```text
restProject/
│
├── main.py
├── resto_Project.py
├── resto_Ai.py
├── test_scenarios.py
├── prompt.md
├── pyproject.toml
└── README.md
```

| File | Description |
|---|---|
| `main.py` | Main entry point for running the application. |
| `resto_Project.py` | Implements the main LangGraph-based restaurant ordering workflow. |
| `resto_Ai.py` | Contains the Groq-powered LLM implementation. |
| `test_scenarios.py` | Tests different order-processing scenarios. |
| `prompt.md` | Contains project requirements and workflow scenarios. |
| `pyproject.toml` | Defines project dependencies and configuration. |

## How It Works

The application follows a stateful order-processing workflow:

1. **Order Placement:** Customer enters a food item and quantity.
2. **Order Extraction:** The system identifies the requested dish and quantity.
3. **Availability Check:** Checks the requested quantity against available menu stock.
4. **Customer Confirmation:** If the requested quantity is unavailable, the customer can accept the available quantity or reorder.
5. **Cooking:** The system simulates the cooking process.
6. **Serving:** Once cooking succeeds, the system proceeds to serving.
7. **Retry Handling:** Failed cooking or serving operations can trigger retry mechanisms.
8. **Order Completion:** The workflow records the final order status.

## Sample Menu

The main implementation contains the following menu items:

| Food Item | Available Quantity |
|---|---:|
| Paneer Butter Masala | 5 |
| Veg Biryani | 3 |
| Masala Dosa | 4 |
| Chicken Tikka | 6 |
| Dal Makhani | 5 |
| Gulab Jamun | 10 |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd restProject
```

### 2. Install Dependencies

Using `uv`:

```bash
uv sync
```

Alternatively, install dependencies using pip:

```bash
pip install langgraph langchain-core langchain-groq python-dotenv pydantic
```

### 3. Run the Application

```bash
python main.py
```

### 4. Place an Order

Example input:

```text
2 veg biryani
```

Follow the application's prompts to accept partial availability or submit another order.

Enter `quit` or `exit` to leave the application.

## Running Test Scenarios

Execute the predefined workflow scenarios using:

```bash
python test_scenarios.py
```

These scenarios demonstrate different order-processing outcomes, including successful completion, customer rejection, and retry handling.

## Groq API Configuration

The separate `resto_Ai.py` implementation uses Groq for LLM-powered order processing.

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

Add your Groq API key before running the LLM implementation.

**Note:** The default `main.py` entry point launches `resto_Project.py`. The Groq-powered implementation is separate.

## Key Concepts Learned

- Building stateful workflows using LangGraph.
- Defining graph nodes, edges, and conditional transitions.
- Managing application state using structured data.
- Implementing interrupt and resume interactions.
- Handling errors and retry mechanisms.
- Integrating LLMs using LangChain and Groq.
- Designing modular backend workflows.

## Limitations

- Cooking and serving operations are simulated.
- Menu inventory is maintained within the application.
- No real payment gateway, kitchen system, or delivery service is integrated.

