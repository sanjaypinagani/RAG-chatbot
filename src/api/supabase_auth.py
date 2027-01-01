"""Supabase Auth adapter; all identity checks are validated against Supabase."""
import uuid
import re
from urllib.parse import urlsplit


class AuthenticationError(Exception):
    pass


class SupabaseAuth:
    def __init__(self, project_url, publishable_key, *, session=None):
        parsed = urlsplit(project_url)
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment or parsed.path not in ('', '/')):
            raise ValueError('A valid HTTPS Supabase project URL is required')
        if not publishable_key:
            raise ValueError('A Supabase publishable key is required')
        if session is None:
            import requests
            session = requests.Session()
        self.url = project_url.rstrip('/') + '/auth/v1'
        self.key = publishable_key
        self.session = session

    def sign_in(self, email, password):
        if not email or not password:
            raise AuthenticationError('Email and password are required')
        if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email.strip()):
            raise AuthenticationError('Enter a valid email address.')
        response = self.session.post(self.url + '/token?grant_type=password',
            headers={'apikey': self.key}, json={'email': email, 'password': password}, timeout=20)
        if not response.ok:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            code = payload.get('error_code') or payload.get('code') or payload.get('error', '')
            description = payload.get('error_description', '')
            if code == 'invalid_credentials' or (code == 'invalid_grant' and description == 'Invalid login credentials'):
                raise AuthenticationError('Incorrect email or password. Please try again.')
            if code == 'email_not_confirmed' or (code == 'invalid_grant' and description == 'Email not confirmed'):
                raise AuthenticationError('Confirm your email address before signing in.')
            if response.status_code == 429:
                raise AuthenticationError('Too many attempts. Please wait and try again.')
            raise AuthenticationError('Sign-in is unavailable. Please try again later.')
        data = response.json()
        token = data.get('access_token')
        if not isinstance(token, str) or not token:
            raise AuthenticationError('Sign-in returned no access token')
        # Do not trust identity in the sign-in response or a client supplied ID.
        owner = self.verify(token)
        return {'access_token': token, 'owner_id': owner}

    def sign_up(self, email, password):
        if not email or '@' not in email:
            raise AuthenticationError('Enter a valid email address.')
        if len(password) < 8:
            raise AuthenticationError('Password must contain at least 8 characters.')
        response = self.session.post(self.url + '/signup', headers={'apikey': self.key},
            json={'email': email, 'password': password}, timeout=20)
        if not response.ok:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            code = payload.get('code', payload.get('error_code', ''))
            if code == 'weak_password':
                weak = payload.get('weak_password') or {}
                reasons = weak.get('reasons') or []
                messages = {'length': 'Use a longer password.', 'characters': 'Include the character types required by the password policy.',
                            'pwned': 'Choose a password that has not appeared in known breaches.'}
                details = ' '.join(messages[reason] for reason in reasons if reason in messages)
                raise AuthenticationError(details or 'Password does not meet the project’s security requirements.')
            if code in ('email_address_invalid', 'validation_failed'):
                raise AuthenticationError('Check the email address and password and try again.')
            if response.status_code == 429:
                raise AuthenticationError('Too many attempts. Please wait and try again.')
            raise AuthenticationError('Could not create the account. Check your details or try again later.')

    def verify(self, access_token):
        if not access_token:
            raise AuthenticationError('Sign-in required')
        response = self.session.get(self.url + '/user',
            headers={'apikey': self.key, 'Authorization': 'Bearer ' + access_token}, timeout=20)
        if not response.ok:
            raise AuthenticationError('Session is invalid or expired')
        try:
            return str(uuid.UUID(response.json()['id']))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise AuthenticationError('Could not verify account identity') from exc
