# 🤖 AI Playground User Manual

This guide will walk you through setting up a custom AI pipeline, ingesting external data, and chatting with your AI.

---

## Step 1: Configure Your Pipeline

First, you need to choose the components for your chatbot. On the **left sidebar**, you'll see three dropdown menus:

* **Choose an Embedding Model:** Select the model that will turn your text into numerical vectors. *`all-MiniLM` is lightweight and fast.*
* **Choose a Vector Database:** Select the database to store and search your vectors. *Both `Redis` and `Weaviate` are excellent choices.*
* **Choose an LLM:** Select the language model that will generate responses.

---

## Step 2: Set Up the Pipeline

Once you have made your selections, you need to initialize the backend system.

1.  Click the red **"Set Up Pipeline"** button.
2.  Wait a few moments. A **green success message** will appear, confirming that your custom AI stack is ready.

---

## Step 3: Ingest Data

Now, let's give your chatbot some knowledge. We'll use the bonus feature to pull information from Wikipedia.

1.  In the sidebar, click on the **"Bonus: MCP Server"** section to expand it.
2.  In the text box, type a **topic** you want the chatbot to learn about (e.g., *solar system*, *cricket*, *Eiffel Tower*).
3.  Click the **"Ingest Data"** button.
4.  A success message will appear once the data has been downloaded, vectorized, and stored in your selected database.

---

## Step 4: Chat with Your AI

Your AI is now configured, set up, and loaded with knowledge. You're ready to ask questions!

1.  Go to the **main chat window** on the right.
2.  Type a **question** related to the topic you just ingested into the chat box at the bottom.
3.  Press **Enter**.
4.  The chatbot will now use the information it retrieved from the database to answer your query.