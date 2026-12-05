import socket
import ssl
import httpx

def main():
    try:
        with socket.create_connection(('uuapi.io',443),timeout=10) as sock:
            print('TCP connected')
            with ssl.create_default_context().wrap_socket(sock,server_hostname='uuapi.io'):
                print('TLS connected')
    except Exception as exc:
        print('Transport:',type(exc).__name__,str(exc))
    try:
        result=httpx.get('https://uuapi.io/v1/models',timeout=15)
        print('Unauthenticated HTTP status:',result.status_code)
    except Exception as exc:
        while exc:
            print('HTTP cause:',type(exc).__name__,str(exc))
            exc=exc.__cause__

if __name__=='__main__':
    main()
