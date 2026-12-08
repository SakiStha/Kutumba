# Kutumba – AI-Powered Smart Hostel Management System

**A Smart, Role-Based Hostel Management and Data Analytics Platform**

Kutumba is a full-stack hostel management system designed to digitize and simplify hostel administration through centralized management, automation, data-driven insights, and an intelligent hostel-specific assistant.

The platform connects students and hostel administrators through a unified system for managing rooms, bed allocations, complaints, leave requests, fee records, mess feedback, and announcements.

It also incorporates a role-aware AI assistant that uses locally trained machine learning models, backend database tools, and hostel knowledge retrieval to provide relevant information while maintaining access-control and privacy boundaries.

---

## 1. Project Objectives

- Digitize traditional hostel management activities.
- Simplify communication between students and hostel administrators.
- Improve room and bed allocation management.
- Provide transparent complaint, leave, and fee tracking.
- Support data-driven hostel administration.
- Provide an intelligent assistant for hostel-related queries.
- Enforce role-based access control to protect student information.

## 2. Key Features

### Hostel Management

- **Room and Bed Management:** Manage hostel blocks, rooms, room types, bed assignments, and occupancy.
- **Student Management:** Maintain student information and hostel allocation records.
- **Complaint Management:** Submit, categorize, prioritize, and track complaints.
- **Leave Management:** Submit and manage student leave requests.
- **Fee Management:** Maintain hostel fee records and payment information.
- **Mess Management:** Collect and analyze mess feedback.
- **Announcements:** Publish hostel notices and important updates.
- **Dashboards:** Provide role-specific views for students and hostel administrators.

### AI-Powered Hostel Assistant

Kutumba includes a hostel-specific assistant designed to answer questions about hostel operations and student records.

Its architecture combines locally trained machine learning, controlled backend tools, document retrieval, and structured response generation.

Key capabilities include:

- Natural-language intent classification.
- Hostel policy and handbook question answering.
- Database-backed student information retrieval.
- Room availability and occupancy queries.
- Warden-specific administrative queries.
- Complaint-related assistance.
- Role-aware responses and privacy protection.

### Machine Learning and Analytics

- Locally trained TF-IDF and Logistic Regression intent classification.
- Complaint category prediction.
- Complaint priority prediction.
- Mess feedback sentiment analysis.
- Evaluation datasets and model performance analysis.

---

## 3. AI Assistant Architecture

The assistant follows a controlled, local-first architecture rather than relying on a general-purpose pretrained language model for its core question-answering workflow.

### Processing Pipeline

1. **User Query:** The student or warden submits a natural-language question.
2. **Intent Classification:** A locally trained TF-IDF and Logistic Regression model identifies the query category.
3. **Access Control:** The backend checks the user's role and permissions.
4. **Tool Execution:** Approved backend functions retrieve the required information from the database.
5. **Knowledge Retrieval:** Hostel-related documents are searched using keyword-based retrieval.
6. **Response Generation:** Structured response templates produce an answer using retrieved information.
7. **Response Delivery:** The assistant returns the result through the frontend.

### AI Assistant Components

| Component | Responsibility |
|---|---|
| Intent Predictor | Classifies user queries into predefined intents |
| Local Assistant Service | Controls query routing and response orchestration |
| Hostel Tools | Retrieves hostel and student-related information |
| Staff Tools | Handles authorized administrative queries |
| Knowledge Retrieval | Searches indexed hostel documents |
| Response Templates | Generates structured and controlled responses |

### Technology Used in the Assistant

- Python
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Joblib
- PostgreSQL
- Keyword-based document retrieval

### Privacy and Security

- Students can access their own personal records.
- Students cannot retrieve private information belonging to other students.
- Administrative queries are restricted to authorized staff roles.
- Role checks are enforced at the backend.
- Database operations use predefined backend functions rather than arbitrary model-generated SQL.
- The assistant is designed to provide hostel-related information and restrict unrelated queries.

---

## 4. Role-Based Access Control

Kutumba provides different capabilities depending on the authenticated user's role.

| Capability | Student | Warden / Authorized Staff |
|---|---|---|
| View personal profile | Yes | Authorized access |
| View own room information | Yes | Yes |
| View own fee information | Yes | Yes |
| View own complaints | Yes | Yes |
| Submit leave requests | Yes | Manage requests |
| View hostel announcements | Yes | Yes |
| View general room availability | Yes | Yes |
| View student occupancy information | Restricted | Authorized |
| Access administrative summaries | No | Authorized |
| Search other students' records | No | Authorized, subject to permissions |

Access restrictions are enforced through backend authorization checks, not merely through frontend visibility.

---

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | Next.js, React, Tailwind CSS |
| Backend | Python, FastAPI |
| Database | PostgreSQL |
| Vector Extension | pgvector |
| Machine Learning | Scikit-learn, TF-IDF, Logistic Regression |
| Model Serialization | Joblib |
| Background Processing | Celery |
| Message Broker | Redis |
| AI Assistant | Local intent classification, backend tools, keyword-based retrieval |
| Development Tools | VS Code, Git, GitHub |
| API Documentation | FastAPI Swagger UI |
| Infrastructure Configuration | Docker Compose |

---

## 6. Repository Structure

```text
Kutumba/
│
├── apps/
│   ├── api/
│   │   ├── app/
│   │   │   ├── ai/
│   │   │   │   ├── services/
│   │   │   │   └── tools/
│   │   │   ├── api/
│   │   │   ├── core/
│   │   │   └── models/
│   │   │
│   │   ├── ml/
│   │   │   ├── models/
│   │   │   ├── intent_train.csv
│   │   │   └── train_intent_model.py
│   │   │
│   │   ├── tests/
│   │   └── requirements.txt
│   │
│   └── web/
│       ├── app/
│       ├── components/
│       └── package.json
│
├── ai/
│   └── evaluation/
│
├── docs/
├── infrastructure/
│
├── DESIGN_SYSTEM.md
├── PROJECT_ARCHITECTURE.md
├── FRONTEND_AUDIT.md
└── README.md
```

---

## 7. Local Development Setup

### Prerequisites

Install the following:

- Python 3.12
- Node.js and npm
- PostgreSQL
- Redis
- Git

Docker is optional if you choose to run the supporting services locally instead of using containers.

### Step 1: Clone the Repository

```bash
git clone https://github.com/SakiStha/Kutumba.git
cd Kutumba
```

### Step 2: Backend Setup

Navigate to the backend:

```bash
cd apps/api
```

Create a virtual environment:

```bash
python3.12 -m venv .venv
```

Activate it on Linux / WSL:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the backend environment variables using the project's environment example, where available.

Ensure PostgreSQL and Redis are configured and running before starting services that depend on them.

### Step 3: Start the Backend

From `apps/api`:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend API:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

### Step 4: Frontend Setup

Open another terminal and navigate to the frontend:

```bash
cd apps/web
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Frontend:

```text
http://localhost:3000
```

Configure the frontend environment variables according to the project's environment example so that the application can communicate with the backend.

---

## 8. Testing

The backend includes tests for assistant functionality and tool-level security.

Run the focused assistant and security tests from `apps/api`:

```bash
.venv/bin/pytest tests/test_local_assistant.py tests/unit/test_tool_security.py
```

Train the local intent classification model using:

```bash
python ml/train_intent_model.py
```

Model training and evaluation should be performed using the project's configured training and test datasets.

---

## 9. Example Assistant Queries

The following examples illustrate the intended student and administrative workflows.

### Student Queries

- "What is my room number?"
- "Who is my roommate?"
- "Show my fee balance."
- "What is the status of my leave request?"
- "Show my complaint status."
- "Are there any available rooms?"
- "What are the hostel rules?"
- "Show the latest announcements."

### Warden / Authorized Staff Queries

- "Show the hostel occupancy."
- "Name all students staying in the hostel."
- "Who is staying in which block?"
- "Which students are sharing rooms?"
- "Which rooms have only one occupant?"
- "Show pending leave requests."
- "Show the complaint summary."

*Administrative queries require the appropriate role and backend permissions.*

---

## 10. Project Documentation

Additional project documentation is available in the repository:

| Document | Description |
|---|---|
| `PROJECT_ARCHITECTURE.md` | System architecture and design |
| `DESIGN_SYSTEM.md` | Frontend design guidelines |
| `FRONTEND_AUDIT.md` | Frontend review and audit notes |
| `docs/` | Supporting project documentation |
| `ai/evaluation/` | AI evaluation resources |

---

## 11. Future Enhancements

- Advanced hostel analytics and reporting.
- Improved intent classification using expanded training datasets.
- More comprehensive hostel document coverage.
- Automated notifications and reminders.
- Enhanced room allocation and occupancy insights.
- Expanded administrative dashboards.
- Improved assistant evaluation and testing.

---

## 12. Team Members

This project was developed collaboratively as part of an academic group project.

- **Saki Sarika Shrestha**
- **Dida Dhungana**
- **Sabiya Awale**

---

## Project Information

**Project Name:** Kutumba – AI-Powered Smart Hostel Management System

**Repository:** [SakiStha/Kutumba](https://github.com/SakiStha/Kutumba)

**Project Type:** Full-Stack Web Application with Machine Learning Integration

**Purpose:** Smart Hostel Management, Automation, and Data-Driven Administration

---

*Kutumba aims to make hostel administration more organized, accessible, transparent, and intelligent through technology.*