# SmartDesk AI
## An intelligent IT and HR operations agent based on LangGraph and Multi Agent Orchestration

This is an Agent that serves as first line IT and HR helpdesk for an organisation.
It consists of RAG and JIRA subagents managed by an orchestrator for answering users' queries related to IT support and company policies.

## Data Collection

The dataset is populated using strova HR policies qa dataset and lvogelFH synthetic IT callcenter tickets.
It consists of 1996 question and answer sets in total. 
All the QnA sets are saved in data/sample.json

## RAG pipeline and tools

QdrantClient was used to store the embeddings of the documents to implement hybrid search (dense embeddings + sparse embeddings + reranking)
[hybrid_search] tool exposed for performing search operations in the RAG based DB.

## JIRA tools

The url used for filing and searching JIRA issues: "https://chetty23.atlassian.net/rest/api/3/user/search"

Email of user to be used for creation/search of JIRA issues: aditi.singpuri.23@gmail.com

[create_jira_ticket, search_jira_tickets] tools exposed for creation and searching of JIRA issues.

## Email and JIRA confirmation interrupts

When JIRA issues need to be created (in absence of relevant information from Knowledge Base) or searched (when user asks for status of their JIRA issues), interrupts will occur to ask the user about their email which shall be used to report the JIRA issue. Currently only "aditi.singpuri.23@gmail.com" is supported.

Once valid email is input (loop will continue in case of invalid email input), user shall be asked to confirm if they want to create a JIRA issue and add any further details if needed. Users must type "yes" or "no" in their input alsong with any other details if needed. A jira issue will be filed in the domain

## Architectural diagram

![Graph Diagram](agent_graph.png)

## Testing steps

a) python main.py
Opens a terminal based chat interface, user may post their queries after : "You > " message is visible on screen

b) streamlit run app.py
Opens a streamlit based chat interface, user can type their queries and interrupt responses in the chat interface

## Test queries and responses

a) Tell me about compensatory offs : 

Compensatory offs are a way for employees to take time off in lieu of extra hours worked, but there are specific guidelines to follow. Not everyone is automatically eligible; for management and leadership roles, CEO approval is needed, while others require management's discretion. It's important to use compensatory offs within 60 days of earning them, and they shouldn't interfere with project deliverables. Approval from your reporting manager is necessary, and any unused compensatory offs won't be carried forward or converted into cash.

To apply, you should email your reporting manager with details about the task that earned you the compensatory off, keeping HR in the loop by CCing them. Once you have your manager's approval, make sure to log the request in the company’s leave management system for it to be officially recognized.

If you have more questions or need further help, just let me know!

b) User query: What are company leave policies ? :

Interrupt: Requested information seems to be missing from our records.
Please provide your email address to create/search a JIRA ticket.

User: aditi.singpuri.23@gmail.com #email registered in jira system

Interrupt: We could not find relevant information. Should I create a JIRA ticket for this issue? Please respond with 'yes' or 'no'. Add any more details if needed.
 
User: yes

Response: I couldn't find the specific details about the general company leave policies, but I do have some information on the compensatory off policy. Compensatory off should be used within 60 days from when it's earned, and it requires approval from your reporting manager. It can't be carried forward beyond 60 days or cashed out. Make sure to get approval in the company's leave management system before taking it.

For more detailed information, I've created a Jira ticket to inquire further. You can track the progress of this request using this link: [KAN-14](https://chetty23.atlassian.net/browse/KAN-14). If you need more help or have other questions, feel free to ask!

c) User query: What are company leave policies ? :

Interrupt: Requested information seems to be missing from our records.
Please provide your email address to create/search a JIRA ticket.

User: test@gmail.com #email not registered in jira system

Interrupt: We could not find relevant information. Should I create a JIRA ticket for this issue? Please respond with 'yes' or 'no'. Add any more details if needed.

User: yes

Response: It looks like I couldn't find specific details about the general company leave policies right now. However, I can share some information about compensatory off: it needs to be approved in the company's leave management system before you take it, should be used within 60 days from when it's earned, and requires your manager's approval without affecting project deliverables. Unused compensatory off won't carry over past the 60-day period and can't be cashed out.

For more specific details, I recommend reaching out directly to your HR department. If you need further assistance, feel free to let me know, and I can help guide you to the right resources.

d) User query: What are company leave policies ? :

Interrupt: Requested information seems to be missing from our records.
Please provide your email address to create/search a JIRA ticket.

User: test@gmail.com #email not registered in jira system

Interrupt: We could not find relevant information. Should I create a JIRA ticket for this issue? Please respond with 'yes' or 'no'. Add any more details if needed.

Response: It looks like I don't have the full details on the company's leave policies right now. However, I can share some information about compensatory off. It needs to be approved in the company's leave management system before you take it, and you should use it within 60 days from when it's earned. Approval from your reporting manager is necessary, and it shouldn't affect project deliverables. Keep in mind that unused compensatory off won't carry over past the 60 days and can't be cashed out.

If you need more specific details or have other questions about the leave policies, feel free to ask, and I can help direct your query to the right department.

e) What is the status of my last JIRA issue ?

Interrupt: Requested information seems to be missing from our records.
Please provide your email address to create/search a JIRA ticket.

User: test@gmail.com #email not registered in jira system

Response: It looks like there aren't any Jira issues reported by you in our system at the moment. If you think this might be a mistake, please try checking again later or provide more details, and I'll be happy to help you further.

f) What is the status of my last JIRA issue ?

Interrupt: Requested information seems to be missing from our records.
Please provide your email address to create/search a JIRA ticket.

User: aditi.singpuri.23@gmail.com

Response: The status of your last JIRA issue, KAN-14, is currently "To Do". You can check out more details about the issue by visiting this link: http://jira.example.com/browse/KAN-14. If you have any more questions or need further assistance, feel free to ask!

## Notes
Kindly replace OPENAI_API_KEY and JIRA_API_TOKEN with valid values in the .env file to run the code
