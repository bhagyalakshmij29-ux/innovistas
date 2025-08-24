from flask import Flask, request, jsonify, render_template
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
from datetime import datetime
import json
import os
from typing import List, Dict
import google.generativeai as genai
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///team_builder.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = 'idk'

db = SQLAlchemy(app)

CORS(app)

genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

# Model for JSON-based responses (profile extraction, team generation)
json_model = genai.GenerativeModel(
    'gemini-1.5-flash',
    generation_config={"response_mime_type": "application/json"}
)
# Model for conversational text responses
text_model = genai.GenerativeModel('gemini-1.5-flash')

class AdminConfig(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    event_name = db.Column(db.String(200), nullable=False)
    total_participants = db.Column(db.Integer, nullable=False)
    number_of_teams = db.Column(db.Integer, nullable=False)
    team_strategy = db.Column(db.String(50), nullable=False, default='balanced')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=True)
    interests_summary = db.Column(db.Text)
    skills = db.Column(db.Text)
    project_preferences = db.Column(db.Text)
    experience_level = db.Column(db.String(50))
    preferred_role = db.Column(db.String(50))
    completed = db.Column(db.Boolean, default=False)
    completed_at = db.Column(db.DateTime)
    team_id = db.Column(db.Integer, db.ForeignKey('team.id'), nullable=True)

class ChatMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class Team(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    combined_skills = db.Column(db.Text)
    project_focus = db.Column(db.String(200))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    members = db.relationship('Student', backref='team', lazy=True)

with app.app_context():
    db.create_all()

def get_ai_response(student_id: int, user_message: str) -> str:
    messages = ChatMessage.query.filter_by(student_id=student_id).order_by(ChatMessage.timestamp).all()
    conversation_context = "\n".join([f"{msg.role}: {msg.content}" for msg in messages])
    
    user_message_count = len([msg for msg in messages if msg.role == 'user'])
    
    if user_message_count == 0:
        system_prompt = """You are a friendly AI assistant helping students find compatible teammates for hackathons and projects. 
        Your goal is to understand their technical skills, interests, project preferences, experience level, and preferred role in teams.
        Start by asking about their programming languages or technical skills. Be conversational and encouraging.
        Keep responses concise but engaging (2-3 sentences max)."""
    elif 1 <= user_message_count <= 3:
        system_prompt = """Continue the conversation to learn more about the student. Your goal is to gather information on:
        1. Technical skills and programming languages
        2. Project interests (e.g., web, mobile, AI, games)
        3. Experience level (beginner, intermediate, advanced)
        4. Preferred role in a team (e.g., leader, developer, designer)
        Ask natural follow-up questions based on their previous answers. Keep it conversational and encouraging."""
    else:
        system_prompt = """You have gathered enough information. Your goal is now to CONCLUDE the conversation. 
        Do NOT ask any more questions.
        Instead, briefly summarize what you've learned about the student's skills and interests.
        End your message by telling them they have provided enough information and can now click the 'Complete Profile' button to finish."""

    full_prompt = f"""
    {system_prompt}
    
    Conversation History:
    {conversation_context}
    
    Student's Latest Message: "{user_message}"
    
    Your Response:
    """
    
    try:
        response = text_model.generate_content(full_prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Error getting AI response: {e}")
        return "I'm having trouble processing that right now. Could you tell me more about your technical interests?"

def extract_student_profile(student_id: int) -> Dict:
    messages = ChatMessage.query.filter_by(student_id=student_id).all()
    conversation = "\n".join([f"{msg.role}: {msg.content}" for msg in messages])
    
    extraction_prompt = f"""
    Analyze this conversation and extract structured information about the student's profile.
    Return a JSON object with the following structure:
    {{
        "skills": ["list", "of", "technical", "skills"],
        "project_preferences": ["web", "mobile", "ai", "etc"],
        "experience_level": "beginner/intermediate/advanced",
        "preferred_role": "developer/leader/designer/researcher",
        "interests_summary": "A detailed 2-3 sentence summary of their main interests, strengths, and what they want to work on. This summary is crucial for matching."
    }}
    Conversation:
    {conversation}
    
    Based on the conversation, extract the information. Be accurate. Use "unknown" for any unclear fields.
    Respond ONLY with a valid JSON object.
    """
    
    try:
        response = json_model.generate_content(extraction_prompt)
        cleaned_response_text = response.text.strip().lstrip('```json').rstrip('```')
        return json.loads(cleaned_response_text)
    except Exception as e:
        print(f"Error extracting profile: {e}")
        return {
            "skills": [], "project_preferences": [], "experience_level": "unknown",
            "preferred_role": "unknown", "interests_summary": "Profile extraction failed",
        }

def generate_teams_with_ai(admin_config: AdminConfig) -> List[Dict]:
    students = Student.query.filter_by(completed=True).all()
    if len(students) < admin_config.number_of_teams:
        raise ValueError("Not enough completed student profiles to form the desired number of teams.")
    
    student_profiles = []
    for student in students:
        profile = {
            'id': student.id, 'name': student.name,
            'skills': json.loads(student.skills or '[]'),
            'project_preferences': json.loads(student.project_preferences or '[]'),
            'experience_level': student.experience_level or 'unknown',
            'preferred_role': student.preferred_role or 'unknown',
            'summary': student.interests_summary or 'No summary available.'
        }
        student_profiles.append(profile)

    strategy_prompt_part = ""
    if admin_config.team_strategy == 'competitive':
        strategy_prompt_part = """
    **Strategy: Competitive Powerhouses**
    - Group students with SIMILAR and advanced skill sets together.
    - Create "specialist" teams (e.g., an AI/ML team, a strong web dev team).
    - Prioritize grouping experts with other experts.
    """
    else: # Default to 'balanced'
        strategy_prompt_part = """
    **Strategy: Balanced and Collaborative**
    - Mix experience levels on each team to encourage mentorship (e.g., pair beginners with advanced students).
    - Distribute diverse skills (e.g., ensure teams have a mix of frontend and backend skills).
    - Create well-rounded teams that can tackle a variety of challenges.
    """

    team_formation_prompt = f"""
    You are an expert team-building assistant for a hackathon. Your task is to form teams from a list of student profiles based on a specific strategy.

    **Goal:** Create exactly {admin_config.number_of_teams} teams from the {len(student_profiles)} available students.
    
    {strategy_prompt_part}

    **Universal Rules:**
    1.  Align teams based on shared project interests where possible.
    2.  Every student must be assigned to exactly one team.
    3.  Distribute students as evenly as possible across the teams.

    **Student Profiles:**
    {json.dumps(student_profiles, indent=2)}

    **Your Output:**
    Based on the profiles and rules, generate a response.
    Respond ONLY with a valid JSON object in the following format. Do not include any other text or markdown.
    {{
      "teams": [
        {{
          "name": "Team 1",
          "description": "A 1-2 sentence summary of this team's combined strengths and potential project focus, reflecting the chosen strategy.",
          "member_ids": [/* list of student integer IDs */]
        }}
      ]
    }}
    """
    
    try:
        response = json_model.generate_content(team_formation_prompt)
        cleaned_response_text = response.text.strip().lstrip('```json').rstrip('```')
        team_data = json.loads(cleaned_response_text)

        final_teams = []
        for team in team_data.get('teams', []):
            team_students = [p for p in student_profiles if p['id'] in team['member_ids']]
            if not team_students: continue

            combined_skills = list(set([skill for student in team_students for skill in student['skills']]))
            project_focus = list(set([pref for student in team_students for pref in student['project_preferences']]))
            
            final_teams.append({
                'name': team['name'], 'members': team_students,
                'description': team['description'], 'combined_skills': combined_skills,
                'project_focus': ', '.join(project_focus)
            })
        return final_teams
    except Exception as e:
        print(f"Error generating teams with AI: {e}")
        raise ValueError("The AI failed to generate valid team structures. Please try again.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/admin/config', methods=['POST'])
def save_admin_config():
    data = request.get_json()
    AdminConfig.query.update({'is_active': False})
    config = AdminConfig(
        event_name=data['eventName'],
        total_participants=data['totalParticipants'],
        number_of_teams=data['numberOfTeams'],
        team_strategy=data.get('teamStrategy', 'balanced')
    )
    db.session.add(config)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Configuration saved successfully'})

@app.route('/api/admin/config', methods=['GET'])
def get_admin_config():
    config = AdminConfig.query.filter_by(is_active=True).first()
    if not config:
        return jsonify({'success': False, 'message': 'No active configuration'})
    return jsonify({
        'success': True,
        'config': {
            'eventName': config.event_name, 'totalParticipants': config.total_participants,
            'numberOfTeams': config.number_of_teams, 'teamStrategy': config.team_strategy,
            'createdAt': config.created_at.isoformat()
        }
    })

@app.route('/api/admin/status', methods=['GET'])
def get_admin_status():
    config = AdminConfig.query.filter_by(is_active=True).first()
    if not config:
        return jsonify({'success': False, 'message': 'No active configuration'})
    students = Student.query.all()
    completed_students = Student.query.filter_by(completed=True).all()
    return jsonify({
        'success': True,
        'status': {
            'config': {
                'eventName': config.event_name, 'totalParticipants': config.total_participants,
                'numberOfTeams': config.number_of_teams, 'teamStrategy': config.team_strategy
            },
            'students': {
                'registered': len(students), 'completed': len(completed_students),
                'list': [{'name': s.name, 'completed': s.completed} for s in students]
            },
            'canGenerateTeams': len(completed_students) >= config.number_of_teams
        }
    })

@app.route('/api/student/register', methods=['POST'])
def register_student():
    data = request.get_json()
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'success': False, 'message': 'Name is required'})
    
    existing = Student.query.filter_by(name=name).first()
    if existing:
        return jsonify({'success': True, 'student_id': existing.id, 'message': 'Welcome back!'})
    
    student = Student(name=name)
    db.session.add(student)
    db.session.commit()
    
    initial_message = ChatMessage(
        student_id=student.id, role='assistant',
        content="Hi! 👋 I'm here to help match you with the perfect teammates. Let's start by learning about your interests, skills, and what kind of projects excite you. What programming languages or technologies are you most comfortable with?"
    )
    db.session.add(initial_message)
    db.session.commit()
    return jsonify({'success': True, 'student_id': student.id, 'message': 'Registration successful!'})

@app.route('/api/chat/message', methods=['POST'])
def send_chat_message():
    data = request.get_json()
    student_id = data.get('student_id')
    message = data.get('message', '').strip()
    
    if not student_id or not message:
        return jsonify({'success': False, 'message': 'Student ID and message are required'})
    
    student = Student.query.get(student_id)
    if not student:
        return jsonify({'success': False, 'message': 'Student not found'})
    
    user_message = ChatMessage(student_id=student_id, role='user', content=message)
    db.session.add(user_message)
    db.session.commit()
    
    ai_response = get_ai_response(student_id, message)
    
    ai_message = ChatMessage(student_id=student_id, role='assistant', content=ai_response)
    db.session.add(ai_message)
    db.session.commit()
    
    user_message_count = ChatMessage.query.filter_by(student_id=student_id, role='user').count()
    can_complete = user_message_count >= 3
    
    return jsonify({'success': True, 'ai_response': ai_response, 'can_complete_profile': can_complete})

@app.route('/api/student/complete', methods=['POST'])
def complete_student_profile():
    data = request.get_json()
    student_id = data.get('student_id')
    
    if not student_id:
        return jsonify({'success': False, 'message': 'Student ID is required'})
    
    student = Student.query.get(student_id)
    if not student:
        return jsonify({'success': False, 'message': 'Student not found'})
    
    profile_data = extract_student_profile(student_id)
    
    student.skills = json.dumps(profile_data.get('skills', []))
    student.project_preferences = json.dumps(profile_data.get('project_preferences', []))
    student.experience_level = profile_data.get('experience_level', 'unknown')
    student.preferred_role = profile_data.get('preferred_role', 'unknown')
    student.interests_summary = profile_data.get('interests_summary', '')
    student.completed = True
    student.completed_at = datetime.utcnow()
    
    db.session.commit()
    return jsonify({'success': True, 'message': 'Profile completed successfully!'})

@app.route('/api/teams/generate', methods=['POST'])
def generate_teams():
    config = AdminConfig.query.filter_by(is_active=True).first()
    if not config:
        return jsonify({'success': False, 'message': 'No active admin configuration'})
    
    try:
        Team.query.delete()
        Student.query.update({'team_id': None})
        db.session.commit()
        
        teams_data = generate_teams_with_ai(config)
        
        for team_data in teams_data:
            team = Team(
                name=team_data['name'], description=team_data['description'],
                combined_skills=json.dumps(team_data['combined_skills']),
                project_focus=team_data['project_focus']
            )
            db.session.add(team)
            db.session.flush()
            
            for member in team_data['members']:
                student = Student.query.get(member['id'])
                if student:
                    student.team_id = team.id
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Teams generated successfully!'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error generating teams: {str(e)}'})

@app.route('/api/teams', methods=['GET'])
def get_teams():
    teams = Team.query.all()
    teams_data = []
    for team in teams:
        members = Student.query.filter_by(team_id=team.id).all()
        teams_data.append({
            'id': team.id, 'name': team.name, 'description': team.description,
            'combined_skills': json.loads(team.combined_skills or '[]'),
            'project_focus': team.project_focus,
            'members': [{
                'name': member.name, 'skills': json.loads(member.skills or '[]'),
                'project_preferences': json.loads(member.project_preferences or '[]'),
                'experience_level': member.experience_level,
                'preferred_role': member.preferred_role
            } for member in members]
        })
    return jsonify({'success': True, 'teams': teams_data})

@app.route('/api/admin/reset', methods=['POST'])
def reset_all_data():
    try:
        ChatMessage.query.delete()
        Student.query.delete()
        Team.query.delete()
        AdminConfig.query.delete()
        db.session.commit()
        return jsonify({'success': True, 'message': 'All data reset successfully'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error resetting data: {str(e)}'})

@app.route('/api/chat/history/<int:student_id>', methods=['GET'])
def get_chat_history(student_id):
    messages = ChatMessage.query.filter_by(student_id=student_id).order_by(ChatMessage.timestamp).all()
    return jsonify({
        'success': True,
        'messages': [{
            'role': msg.role, 'content': msg.content,
            'timestamp': msg.timestamp.isoformat()
        } for msg in messages]
    })

if __name__ == '__main__':
    if not os.getenv('GEMINI_API_KEY'):
        print("⚠️  Warning: GEMINI_API_KEY environment variable not set!")
        print("   Create a .env file and add GEMINI_API_KEY='your-api-key-here'")
    app.run(debug=True, host='0.0.0.0', port=5000)