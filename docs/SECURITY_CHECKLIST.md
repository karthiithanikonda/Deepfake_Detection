# Application security checklist

Version 3.0.0, 25 December 2026. "Tested" means an automated test in `tests/test_api.py` covers it.

| Rule | How | Tested |
|---|---|---|
| Only allowed file types | extension list, then FFprobe reads the real contents | yes |
| Empty, damaged and renamed files are refused | 400, 415 or 422 with a clear message | yes |
| Size and length limits | counted while the file arrives, 413 above the limit | yes |
| File names from users are never used as paths | random names on disk, the original name is only text | yes |
| Uploads are removed | after each analysis and after each refused upload | yes |
| Passwords | Argon2 hashes only | yes |
| Repeated wrong passwords | 429 after 8 tries in 5 minutes, per server process | yes |
| Users see only their own analyses | every call checks the owner, others get 404 | yes |
| SQL injection | SQLAlchemy with bound values only | yes |
| Secrets | from `.env`, which Git ignores. Production refuses to start without `SECRET_KEY` | yes |
| Browser access from other sites | CORS allows only the listed addresses | yes |
| Errors | details go to the server log, users get a short message | partly |
| HTTPS | not included. Put a reverse proxy with a certificate in front before using it outside this computer | no |
| Email check, password reset, account deletion | not implemented | no |
