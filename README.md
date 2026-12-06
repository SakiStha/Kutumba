# Kutumba – AI-Powered Smart Hostel Management System

Kutumba is an AI-powered hostel management and data analytics system designed to simplify hostel administration, improve communication between students and wardens, and make hostel operations more efficient.

The project brings essential hostel services together in one platform, including room management, complaints, leave requests, fee tracking, mess feedback, and announcements. It also integrates AI-based features to support complaint analysis and decision-making.

## Features

### Hostel Management
- Room and student management
- Student and warden dashboards
- Complaint submission and tracking
- Leave request management
- Hostel fee tracking
- Mess feedback and announcements

### AI and Data Analytics
- Automatic complaint category classification
- Complaint priority detection
- Sentiment analysis of mess feedback
- AI-assisted hostel management insights

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Next.js |
| Backend | Python, FastAPI |
| Database | PostgreSQL |
| Vector Database | pgvector |
| AI Integration | Google Gemini API |
| Machine Learning | Python, scikit-learn |
| Background Tasks | Redis, Celery |
| Infrastructure | Docker Compose |

## Machine Learning

Kutumba includes local machine-learning components for complaint management.

- Complaint category classification
- Complaint priority prediction
- Evaluation using independent test datasets
- Rule-based logic to support priority decisions

## Project Structure

```text
Kutumba/
├── apps/
│   ├── api/             # FastAPI backend
│   └── web/             # Next.js frontend
├── ai/                  # AI evaluation resources
├── infrastructure/      # Docker configuration
├── docs/                # Project documentation
└── README.md
```

## Getting Started

### Prerequisites
- Python 3.12
- Node.js 22 or later
- npm
- Docker Desktop
- PostgreSQL

### Setup

1. Configure the backend environment using `apps/api/.env.example`.
2. Configure the frontend environment using `apps/web/.env.example`.
3. Start the database and Redis services using Docker Compose.
4. Install the backend and frontend dependencies.
5. Start the backend and frontend development servers.



*Refer to the application configuration and project documentation for the exact environment variables and startup commands.*

## Team Members

This project was developed collaboratively as a group project.

- **Saki Sarika Shrestha**
- **Dida Dhungana**
- **Sabiya Awale**

## Project Purpose

Kutumba aims to improve traditional hostel administration through digital management, automation, and data-driven decision-making.

---

**Project:** Kutumba – AI-Powered Smart Hostel Management System
**Repository:** [SakiStha/Kutumba](https://github.com/SakiStha/Kutumba)