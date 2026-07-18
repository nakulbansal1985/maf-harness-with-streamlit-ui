# Microsoft Agent Framework Harness with Streamlit

## Overview

The Microsoft Agent Framework harness is an experimental, batteries-included agent created with `create_harness_agent`. It provides an interactive agent runtime with built-in tool use, file access, streaming updates, conversation sessions, and human approval for sensitive tool calls.

This repository wraps that harness in an `AgentHarness` class and connects it to a Streamlit chat interface. The application:

- Connects to a model deployed in a Microsoft Foundry project.
- Streams agent responses and tool activity into the UI.
- Maintains an independent conversation session for each browser tab.
- Lets the user approve or deny requested tool calls.
- Displays cumulative input and output token usage.

> [!CAUTION]
> File access is enabled for the harness. Run the app only from a trusted directory and review tool approval requests before allowing them.

## Prerequisites

Before running the application, you need:

- Python 3.10 or later.
- An Azure subscription and a Microsoft Foundry project.
- Azure CLI installed and authenticated.
- The **Foundry User** RBAC role assigned to your identity at the Foundry project scope.
- An OpenAI model deployed in that project. A GPT-5-series model is preferred when one is available in your region and subscription quota.

### Prepare Microsoft Foundry

1. Open your project in the [Microsoft Foundry portal](https://ai.azure.com/).
2. Open the model catalog, select an OpenAI model, and create a deployment. Prefer an available GPT-5-series model.
3. Record the **deployment name**. The application needs this name, which may differ from the model's catalog name.
4. Copy the project endpoint from the project's **Overview** page. It normally resembles `https://<resource>.services.ai.azure.com/api/projects/<project>`.
5. Ensure your user account has the **Foundry User** role at the project scope. See [Microsoft Foundry RBAC](https://learn.microsoft.com/azure/ai-foundry/concepts/rbac-ai-foundry) for role assignment guidance.
6. Authenticate locally:

   ```powershell
   az login
   az account set --subscription "<subscription-id-or-name>"
   ```

Model availability and quota vary by region and subscription. See the [Microsoft Foundry model deployment documentation](https://learn.microsoft.com/azure/ai-foundry/how-to/deploy-models-openai) if a preferred deployment option is unavailable.

## Configure the environment

First, copy the provided template to `.env`.

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

Then edit `.env` and replace both placeholders:

```dotenv
AZURE_AI_PROJECT_ENDPOINT=https://<foundry-resource>.services.ai.azure.com/api/projects/<project-name>
AZURE_AI_MODEL_DEPLOYMENT_NAME=<your-model-deployment-name>
```

- `AZURE_AI_PROJECT_ENDPOINT` is the URL of the Foundry project, not a standalone Azure OpenAI resource endpoint.
- `AZURE_AI_MODEL_DEPLOYMENT_NAME` is the deployment name created inside that project.

The app loads these values from `.env`; operating-system environment variables take precedence when both are set. The `.env` file is ignored by Git and should remain local. Keep project URLs, deployment names, and any future configuration or secrets there; commit only placeholder values in `.env.example`.

## Main application files

### `agent_harness.py`

Contains the application-independent agent layer. Its `AgentHarness` class:

- Loads configuration from `.env` and the process environment.
- Creates a `FoundryChatClient` authenticated through `DefaultAzureCredential`.
- Creates the Microsoft Agent Framework harness agent and conversation session.
- Runs async agent streams safely on a persistent background event loop.
- Normalizes streamed text, tool activity, approvals, errors, and token usage for synchronous UI consumers.
- Builds approval responses and resets conversation sessions.

This module deliberately has no Streamlit dependency, so its harness logic can be reused by another interface.

### `streamlit_app.py`

Contains the Streamlit UI. It renders chat history, streams assistant output, displays agent activity, collects tool approval decisions, tracks token totals, shows the active provider and model, and supports starting a new conversation.

## Install the application

From this repository folder, create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python -m venv venv
source venv/bin/activate
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the application

Confirm that you are signed in to Azure, then launch Streamlit:

```powershell
az login
streamlit run streamlit_app.py
```

Streamlit will print the local URL, typically `http://localhost:8501`. Open it in a browser and send a message through the chat input.

To stop the app, press `Ctrl+C` in the terminal.

## Troubleshooting

- **Authentication error:** Run `az login` again and verify that the selected account has the **Foundry User** role on the correct project.
- **Model or resource not found:** Check that the project endpoint is complete and that `AZURE_AI_MODEL_DEPLOYMENT_NAME` exactly matches the deployment name.
- **Authorization changes are not visible:** Azure RBAC assignments can take a few minutes to propagate; sign in again after the assignment becomes effective.
- **No suitable GPT-5 deployment option:** Choose another available OpenAI model or request/check quota for the required model and region.

