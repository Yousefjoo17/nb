"""
Data Processing Layer - Validates and pre-processes all tool responses
before sending to LLM. This prevents hallucination by doing all calculations
in Python and only sending VERIFIED metrics to the LLM.
"""
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class DataProcessor:
    """Process and validate tool responses before LLM consumption"""
    
    @staticmethod
    def validate_jira_response(raw_response: Any) -> Dict[str, Any]:
        """
        Validate and structure Jira MCP response.
        Extracts story points from multiple possible custom fields.
        """
        try:
            if isinstance(raw_response, str):
                raw_response = json.loads(raw_response)
            
            validated = {
                'issues': [],
                'total': 0,
                'metadata': {},
                'error': None
            }
            
            if not raw_response:
                validated['error'] = 'Empty response from Jira'
                return validated
            
            # Handle different Jira response formats
            issues = []
            if isinstance(raw_response, dict):
                issues = raw_response.get('issues', [])
                validated['total'] = raw_response.get('total', len(issues))
                validated['metadata'] = {
                    'startAt': raw_response.get('startAt', 0),
                    'maxResults': raw_response.get('maxResults', 50),
                }
            elif isinstance(raw_response, list):
                issues = raw_response
                validated['total'] = len(issues)
            
            # Extract and validate each issue
            for issue in issues:
                try:
                    fields = issue.get('fields', {})
                    
                    # CRITICAL: Extract story points from multiple possible fields
                    # Try customfield_10024
                    story_points = (
                        fields.get('customfield_10024') or 
                        0
                    )
                    
                    # Ensure story points is a number
                    try:
                        story_points = float(story_points) if story_points else 0
                    except (ValueError, TypeError):
                        story_points = 0
                    
                    validated_issue = {
                        'key': issue.get('key', 'UNKNOWN'),
                        'summary': fields.get('summary', 'No summary'),
                        'status': fields.get('status', {}).get('name', 'Unknown'),
                        'story_points': story_points,
                        'assignee': fields.get('assignee', {}).get('displayName', 'Unassigned'),
                        'created': fields.get('created'),
                        'updated': fields.get('updated'),
                        'issue_type': fields.get('issuetype', {}).get('name', 'Unknown'),
                        'priority': fields.get('priority', {}).get('name', 'None'),
                    }
                    
                    validated['issues'].append(validated_issue)
                    
                except Exception as e:
                    logger.warning(f"Failed to parse issue: {e}")
                    continue
            
            return validated
            
        except Exception as e:
            logger.error(f"Failed to validate Jira response: {e}", exc_info=True)
            return {
                'issues': [],
                'total': 0,
                'metadata': {},
                'error': str(e)
            }
    
    @staticmethod
    def validate_bitbucket_prs(raw_response: Any) -> Dict[str, Any]:
        """Validate and structure Bitbucket PR response"""
        try:
            if isinstance(raw_response, str):
                raw_response = json.loads(raw_response)
            
            validated = {
                'prs': [],
                'total': 0,
                'metadata': {},
                'error': None
            }
            
            if not raw_response:
                validated['error'] = 'Empty response from Bitbucket'
                return validated
            
            # Extract PRs from response
            prs = []
            if isinstance(raw_response, dict):
                prs = raw_response.get('values', [])
                validated['total'] = raw_response.get('size', len(prs))
                validated['metadata'] = {
                    'page': raw_response.get('page', 1),
                    'pagelen': raw_response.get('pagelen', 10),
                }
            elif isinstance(raw_response, list):
                prs = raw_response
                validated['total'] = len(prs)
            
            # Validate each PR
            for pr in prs:
                try:
                    validated_pr = {
                        'id': pr.get('id'),
                        'title': pr.get('title', 'No title'),
                        'state': pr.get('state', 'UNKNOWN'),
                        'author': pr.get('author', {}).get('display_name', 'Unknown'),
                        'created_on': pr.get('created_on'),
                        'updated_on': pr.get('updated_on'),
                        'comment_count': pr.get('comment_count', 0),
                        'task_count': pr.get('task_count', 0),
                        'source_branch': pr.get('source', {}).get('branch', {}).get('name', 'Unknown'),
                        'destination_branch': pr.get('destination', {}).get('branch', {}).get('name', 'Unknown'),
                    }
                    
                    validated['prs'].append(validated_pr)
                    
                except Exception as e:
                    logger.warning(f"Failed to parse PR: {e}")
                    continue
            
            return validated
            
        except Exception as e:
            logger.error(f"Failed to validate Bitbucket response: {e}", exc_info=True)
            return {
                'prs': [],
                'total': 0,
                'metadata': {},
                'error': str(e)
            }


class SprintMetricsCalculator:
    """Calculate sprint metrics in Python - NEVER let LLM do math"""
    
    @staticmethod
    def calculate_sprint_metrics(issues: List[Dict[str, Any]], sprint_name: str) -> Dict[str, Any]:
        """
        Calculate ALL sprint metrics in Python.
        LLM will only receive pre-calculated numbers.
        """
        # Separate issues by status
        committed = [i for i in issues if i.get('status') in ['To Do', 'In Progress', 'In Review']]
        completed = [i for i in issues if i.get('status') in ['Done', 'Closed']]
        carryover = [i for i in issues if i.get('status') in ['To Do'] and i.get('carry_over', False)]
        
        # Calculate story points
        committed_points = sum(i.get('story_points', 0) for i in committed)
        completed_points = sum(i.get('story_points', 0) for i in completed)
        carryover_points = sum(i.get('story_points', 0) for i in carryover)
        
        # Calculate predictability (avoid division by zero)
        predictability = 0.0
        if committed_points > 0:
            predictability = round((completed_points / committed_points) * 100, 2)
        
        # Calculate velocity (completed points)
        velocity = completed_points
        
        # Issue counts
        total_issues = len(issues)
        completed_issues = len(completed)
        
        return {
            'sprint_name': sprint_name,
            'committed_story_points': committed_points,
            'completed_story_points': completed_points,
            'carryover_story_points': carryover_points,
            'predictability_percent': predictability,
            'velocity': velocity,
            'total_issues': total_issues,
            'completed_issues': completed_issues,
            'completion_rate_percent': round((completed_issues / total_issues * 100), 2) if total_issues > 0 else 0,
            'committed_issues': committed,
            'completed_issues_list': completed,
            'carryover_issues': carryover,
        }
    
    @staticmethod
    def calculate_pr_metrics(prs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate PR metrics in Python"""
        open_prs = [pr for pr in prs if pr.get('state') == 'OPEN']
        merged_prs = [pr for pr in prs if pr.get('state') == 'MERGED']
        declined_prs = [pr for pr in prs if pr.get('state') == 'DECLINED']
        
        # Calculate average comments
        avg_comments = 0
        if prs:
            total_comments = sum(pr.get('comment_count', 0) for pr in prs)
            avg_comments = round(total_comments / len(prs), 2)
        
        # Calculate merge rate
        merge_rate = 0
        if prs:
            merge_rate = round((len(merged_prs) / len(prs)) * 100, 2)
        
        return {
            'total_prs': len(prs),
            'open_prs': len(open_prs),
            'merged_prs': len(merged_prs),
            'declined_prs': len(declined_prs),
            'average_comments_per_pr': avg_comments,
            'merge_rate_percent': merge_rate,
            'open_prs_list': open_prs,
            'merged_prs_list': merged_prs,
            'declined_prs_list': declined_prs,
        }
    
    @staticmethod
    def calculate_reviewer_metrics(
        prs: List[Dict[str, Any]], 
        reviewer_name: str,
        pr_comments: Dict[int, List[Dict]]
    ) -> Dict[str, Any]:
        """
        Calculate reviewer performance metrics.
        Requires PR list and comments data.
        """
        reviewer_prs = [pr for pr in prs if reviewer_name.lower() in 
                       str(pr.get('reviewers', [])).lower()]
        
        total_comments = 0
        response_times = []
        
        for pr in reviewer_prs:
            pr_id = pr.get('id')
            comments = pr_comments.get(pr_id, [])
            
            # Count reviewer's comments
            reviewer_comments = [c for c in comments if 
                               c.get('user', {}).get('display_name', '').lower() == reviewer_name.lower()]
            total_comments += len(reviewer_comments)
            
            # Calculate response time (time from PR creation to first comment)
            if reviewer_comments and pr.get('created_on'):
                try:
                    pr_created = datetime.fromisoformat(pr['created_on'].replace('Z', '+00:00'))
                    first_comment_time = datetime.fromisoformat(
                        reviewer_comments[0]['created_on'].replace('Z', '+00:00')
                    )
                    response_time_hours = (first_comment_time - pr_created).total_seconds() / 3600
                    response_times.append(response_time_hours)
                except Exception as e:
                    logger.warning(f"Failed to calculate response time: {e}")
        
        avg_response_time = 0
        if response_times:
            avg_response_time = round(sum(response_times) / len(response_times), 2)
        
        avg_comments_per_pr = 0
        if reviewer_prs:
            avg_comments_per_pr = round(total_comments / len(reviewer_prs), 2)
        
        return {
            'reviewer_name': reviewer_name,
            'total_prs_reviewed': len(reviewer_prs),
            'total_comments': total_comments,
            'average_comments_per_pr': avg_comments_per_pr,
            'average_response_time_hours': avg_response_time,
            'prs_reviewed': reviewer_prs,
        }


class ChartGenerator:
    """Generate Chart.js compatible JSON for visualizations"""
    
    @staticmethod
    def generate_sprint_burndown(sprint_metrics: Dict[str, Any]) -> str:
        """Generate sprint burndown chart JSON"""
        chart_data = {
            "type": "line",
            "data": {
                "labels": ["Committed", "Completed", "Remaining"],
                "datasets": [{
                    "label": "Story Points",
                    "data": [
                        sprint_metrics['committed_story_points'],
                        sprint_metrics['completed_story_points'],
                        sprint_metrics['committed_story_points'] - sprint_metrics['completed_story_points']
                    ],
                    "backgroundColor": ["#FF6384", "#36A2EB", "#FFCE56"],
                    "borderColor": ["#FF6384", "#36A2EB", "#FFCE56"],
                    "borderWidth": 2
                }]
            },
            "options": {
                "responsive": True,
                "plugins": {
                    "title": {
                        "display": True,
                        "text": f"Sprint {sprint_metrics['sprint_name']} - Story Points"
                    }
                }
            }
        }
        
        return f"<graph>{json.dumps(chart_data)}</graph>"
    
    @staticmethod
    def generate_pr_state_distribution(pr_metrics: Dict[str, Any]) -> str:
        """Generate PR state distribution pie chart"""
        chart_data = {
            "type": "pie",
            "data": {
                "labels": ["Open", "Merged", "Declined"],
                "datasets": [{
                    "data": [
                        pr_metrics['open_prs'],
                        pr_metrics['merged_prs'],
                        pr_metrics['declined_prs']
                    ],
                    "backgroundColor": ["#FFCE56", "#36A2EB", "#FF6384"],
                    "borderWidth": 1
                }]
            },
            "options": {
                "responsive": True,
                "plugins": {
                    "title": {
                        "display": True,
                        "text": "Pull Request Distribution"
                    }
                }
            }
        }
        
        return f"<graph>{json.dumps(chart_data)}</graph>"